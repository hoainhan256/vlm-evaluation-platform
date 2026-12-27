"""Local, pinned inference backends. No benchmark labels are sent to the models."""
import os

MODELS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "IDEA-Research/grounding-dino-tiny": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
}

PROMPT = """Extract visual facts asserted by the answer. Use the question ONLY to resolve short answers and pronouns.
Return only a JSON array of arrays [object, property, value, exact quote from answer].
Use short concrete English noun names. Properties: present (yes/no), color, count (digits),
left/right/above/below (value is another object), action, other. Split extra details into separate facts.
Never turn a negated action into an absent object. Keep speculation and complex negatives as other.
Q: What color is the car? A: Red. There are two dogs and no cats.
[["car","color","red","Red"],["dogs","count","2","two dogs"],["cats","present","no","no cats"]]
Q: Is there a horse? A: No.
[["horse","present","no","No"]]
Q: Who is sitting on the bench? A: No one is sitting on the bench.
[["person","other","not sitting on bench","No one is sitting on the bench"]]"""


class Models:
    def __init__(self):
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer, AutoProcessor,
                                  AutoModelForZeroShotObjectDetection, SiglipModel)
        self.device = os.getenv("VLM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

        def load(cls, name, **kwargs):
            return cls.from_pretrained(name, revision=MODELS[name], cache_dir=os.getenv("VLM_HF_CACHE_DIR"), **kwargs)

        text, dino, siglip = MODELS
        self.tokenizer = load(AutoTokenizer, text)
        self.lm = load(AutoModelForCausalLM, text, dtype=torch.float16 if self.device.startswith("cuda")
                       else torch.float32).to(self.device).eval()
        self.processor = load(AutoProcessor, dino)
        self.dino = load(AutoModelForZeroShotObjectDetection, dino).to(self.device).eval()
        self.clip_processor = load(AutoProcessor, siglip)
        self.clip = load(SiglipModel, siglip).to(self.device).eval()

    def extract(self, question, answer):
        messages = [{"role": "system", "content": PROMPT},
                    {"role": "user", "content": f"Q: {question}\nA: {answer}"}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        output = self.lm.generate(**inputs, do_sample=False, max_new_tokens=512)
        return self.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def boxes(self, image, name):
        inputs = self.processor(images=image, text=name + ".", return_tensors="pt").to(self.device)
        output = self.dino(**inputs)
        hits = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[image.size[::-1]])[0]
        from torchvision.ops import nms
        keep = nms(hits["boxes"], hits["scores"], 0.45)
        return [(hits["scores"][i].item(), hits["boxes"][i].round().int().tolist()) for i in keep]

    def scores(self, crop, texts):
        inputs = self.clip_processor(images=crop, text=texts, padding="max_length", truncation=True,
                                     return_tensors="pt").to(self.device)
        return self.clip(**inputs).logits_per_image[0].sigmoid().tolist()
