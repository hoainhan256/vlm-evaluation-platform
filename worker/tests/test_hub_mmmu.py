import unittest

from worker.hub_benchmark import message_content


class MMMUContentTests(unittest.TestCase):
    def test_shuffled_image_options_follow_marker_order(self):
        images = {1: object(), 2: object()}
        content = message_content("Choose one.\nA. <image 2>\nB. <image 1>\n", images, inline_images=True)
        self.assertEqual([item["image"] for item in content if item["type"] == "image"], [images[2], images[1]])
        self.assertEqual(content[0]["text"], "Choose one.\nA. ")

    def test_missing_marked_image_fails_before_inference(self):
        with self.assertRaisesRegex(ValueError, "unavailable image"):
            message_content("What is in <image 2>?", {1: object()}, inline_images=True)
