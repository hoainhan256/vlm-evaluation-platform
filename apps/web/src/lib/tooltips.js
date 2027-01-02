export const TOOLTIPS = {
  executionMode: {
    label: 'Chế độ chạy mô hình GPU',
    title: 'Chọn 1 trong 3 cách chạy mô hình',
    summary: 'Mọi bước chạy mô hình trong hệ thống đều hỗ trợ đầy đủ 3 lựa chọn để cân bằng giữa tốc độ, VRAM và chi phí.',
    options: [
      {
        name: 'GPU cục bộ',
        tag: 'Offline · Miễn phí',
        when: 'Chạy trực tiếp trên card GPU của máy hiện tại, không gửi ảnh ra ngoài và không cần mạng.',
      },
      {
        name: 'GPU Cloud (Kaggle / Google Colab)',
        tag: '0% GPU máy · T4/L4/A100',
        when: 'Đẩy phần chạy nặng sang GPU miễn phí hoặc cloud trên Google Colab / Kaggle để máy cá nhân luôn mát và có VRAM 15–40 GB.',
      },
      {
        name: 'Mô hình API',
        tag: 'Nhanh nhất · 0% GPU',
        when: 'Gọi trực tiếp Gemini Flash/Pro hoặc endpoint chuẩn OpenAI mà không cần nạp trọng số trên GPU.',
      },
    ],
  },

  triJurySlots: {
    label: 'Chọn nơi chạy cho từng bước Tri-Jury v1',
    title: 'Tùy chỉnh 3 bước giám khảo độc lập',
    summary: 'Mỗi giám khảo trong Hội đồng 3 họ có thể chạy riêng trên GPU cục bộ, GPU Cloud (Colab/Kaggle) hoặc Mô hình API.',
    options: [
      {
        name: 'Bước 1 (Slot 1 · Qwen3-VL-4B + DINO)',
        when: 'Kiểm chứng từng khẳng định chi tiết và định vị vùng mâu thuẫn. Có thể đẩy sang Colab/Kaggle hoặc API để giải phóng GPU máy.',
      },
      {
        name: 'Bước 2 (Slot 2 · InternVL3.5-8B + DINO)',
        when: 'Giám khảo khác họ đối chứng chéo. Chạy rất thoải mái trên Colab/Kaggle T4 (15 GB VRAM) hoặc API.',
      },
      {
        name: 'Bước 3 (Slot 3 · Phân xử ~30% ca bất đồng)',
        when: 'Chỉ chạy khi Bước 1 và Bước 2 bất đồng (1–1). Dùng API (Gemini Flash) hoặc GPU Cloud giúp rút ngắn đáng kể thời gian chờ.',
      },
    ],
    tip: 'Nếu cả Bước 1 và Bước 2 đều dùng Mô hình API, nên điền 2 Model ID khác nhau để giữ độ đa dạng giám khảo.',
  },

  cloudPlatform: {
    label: 'Nền tảng GPU Cloud',
    title: 'Chọn Kaggle 1-Click hoặc Google Colab',
    options: [
      {
        name: 'Kaggle 1-Click Tự động (REST API)',
        tag: 'Khuyên dùng · 1 nút bấm',
        when: 'Chỉ cần chọn file kaggle.json (hoặc nhập Username + API Key) một lần duy nhất, chọn GPU T4 x2 hoặc P100 ngay trên web rồi bấm chạy — tự đẩy bài và tự tải kết quả về mà không cần cài Kaggle CLI hay MongoDB.',
      },
      {
        name: 'Google Colab (Mở thẳng Colab + Live GPU Tunnel)',
        tag: 'T4 / L4 / A100',
        when: 'Bấm 1 nút mở thẳng notebook trên Google Colab đã đăng nhập sẵn, chọn GPU rồi chạy cell để nối tunnel về web. Phù hợp khi muốn dùng GPU L4/A100 hoặc giữ model nóng liên tục.',
      },
      {
        name: 'Kaggle Notebook · Live GPU Tunnel',
        tag: '30 giờ GPU/tuần',
        when: 'Mở file .ipynb trên Kaggle Notebook và nối qua Tunnel URL nếu bạn muốn giữ mô hình nạp sẵn trên GPU qua nhiều lượt chạy liên tiếp.',
      },
    ],
  },

  kaggleGpu: {
    label: 'Loại GPU Kaggle',
    title: 'Chọn loại GPU chạy trực tiếp trên Kaggle',
    summary: 'Backend tự gửi đúng cấu hình phần cứng lên Kaggle API mà bạn không cần mở tab Kaggle để bấm chọn tay.',
    options: [
      {
        name: 'NVIDIA Tesla T4 x2 (30 GB VRAM)',
        tag: 'Khuyên dùng · Miễn phí',
        when: 'Có tổng 30 GB VRAM (2 thẻ T4 15 GB), chạy thoải mái cả InternVL3.5-8B, Gemma-4-12B-HD lẫn các model Hugging Face nặng mà không tràn bộ nhớ.',
      },
      {
        name: 'NVIDIA Tesla P100 (16 GB VRAM)',
        tag: '1 GPU mạnh · Miễn phí',
        when: 'Phù hợp khi chạy 1 model cỡ 4B–8B (như Qwen3-VL-4B, SmolVLM2) với tốc độ suy luận ổn định trên một thẻ GPU duy nhất.',
      },
      {
        name: 'CPU Cloud Kaggle',
        tag: 'Không tốn quota 30h GPU',
        when: 'Dùng khi bạn muốn chạy model rất nhẹ (như Qwen2.5-1.5B) hoặc kiểm tra luồng mà không tiêu hao hạn mức 30 giờ GPU miễn phí mỗi tuần.',
      },
    ],
    tip: 'Lưu ý: Tài khoản Kaggle cần đã xác minh số điện thoại (Phone Verification) để bật hạn mức 30 giờ GPU miễn phí mỗi tuần.',
  },

  cloudWorkerUrl: {
    label: 'Cloud GPU Worker URL',
    title: 'Địa chỉ HTTPS Tunnel từ Colab / Kaggle',
    summary: 'Sao chép dòng Cloud GPU Worker URL (dạng https://xxxx.trycloudflare.com) in ra ở Cell 3 trong Notebook Colab/Kaggle.',
    options: [
      {
        name: 'Dán trực tiếp trên web',
        when: 'Tiện mỗi khi bạn mở một phiên Colab/Kaggle mới.',
      },
      {
        name: 'Đặt VLM_CLOUD_GPU_URL trong .env',
        when: 'Tự điền sẵn cho cả 3 màn hình Tạo benchmark, Detect và Chấm điểm B06.',
      },
    ],
  },

  cloudAuthToken: {
    label: 'Cloud Auth Token',
    title: 'Mã xác thực Bearer cho GPU Cloud Worker',
    summary: 'Sao chép dòng Cloud Auth Token (vlm-cloud-...) in ở Cell 3. Token chỉ giữ tạm trong RAM của phiên chạy, không bao giờ lưu vào DB hay Git.',
    options: [
      {
        name: 'Dán trực tiếp trên web',
        tag: 'Theo từng phiên Colab/Kaggle',
        when: 'Phù hợp mỗi khi bạn mở phiên Notebook mới với token sinh ngẫu nhiên ở Cell 3.',
      },
      {
        name: 'Đặt VLM_CLOUD_GPU_TOKEN trong .env',
        when: 'Phù hợp khi bạn cố định một token chung cho cả Colab/Kaggle và máy cục bộ để đỡ phải dán lại nhiều lần.',
      },
    ],
  },

  hallusionBackend: {
    label: 'Chế độ phát hiện HallusionBench',
    title: 'Chọn single_sample hay paired_audit trên HallusionBench?',
    summary: 'Cả hai chế độ đều chạy hoàn toàn không dùng đáp án chuẩn (0% GT leakage) và bảo toàn các mẫu chỉ văn bản v=0.',
    options: [
      {
        name: 'Xác suất đơn lẻ (single_sample)',
        tag: 'D2 + OCR v2 · Thực tế',
        when: 'Chấm xác suất ảo giác p_hallucination cho từng câu trả lời độc lập mà không cần biết ảnh đối chứng đi cặp. Phù hợp nhất với ngữ cảnh suy luận thực tế.',
      },
      {
        name: 'Kiểm toán cặp ảnh (paired_audit)',
        tag: 'D1 + D2 + OCR v2 · Đầy đủ nhất',
        when: 'Kết hợp thêm kiểm tra tính bất biến giữa ảnh gốc và ảnh biến đổi (v=1/v=2) để phát hiện mô hình trả lời y hệt bất chấp ảnh đã thay đổi.',
      },
    ],
    tip: 'Hai chế độ lưu vào 2 file sidecar riêng nên bạn có thể chuyển xem song song ở thanh Lịch sử kết quả Detect.',
  },

  mmhalBackend: {
    label: 'Giám khảo phân xử (Tri-Jury v1)',
    title: 'Chọn giám khảo phân xử cho Tri-Jury v1',
    summary: 'Cả 2 chế độ đều chạy Slot 1 (Qwen3-VL-4B) và Slot 2 (InternVL3.5-8B) trên máy, chỉ gọi Slot 3 ở khoảng 30% ca bất đồng.',
    options: [
      {
        name: 'Gemma-4-12B cục bộ',
        tag: 'Offline · Miễn phí',
        when: 'Chạy hoàn toàn trên máy, không tốn phí API và không gửi ảnh ra ngoài. Hợp khi bạn muốn tái lập đúng mốc kiểm định (80.0% Recall GPT-6, 91.2% trên SmolVLM2).',
      },
      {
        name: 'Mô hình API (Gemini / OpenAI-compatible)',
        tag: 'Nhanh · Dùng cloud',
        when: 'Rút ngắn bước phân xử bằng Gemini 2.5 Flash hoặc Pro. Hợp khi bạn muốn chạy nhanh hơn ở lượt 3 hoặc tận dụng gói miễn phí / $10 credit Google Cloud.',
      },
    ],
    tip: 'Hai chế độ lưu kết quả vào 2 file riêng nên bạn có thể chạy thử và so sánh song song mà không ghi đè nhau.',
  },

  apiProvider: {
    label: 'Nhà cung cấp API phân xử',
    title: 'Nên chọn nhà cung cấp API nào?',
    summary: 'Chọn sẵn nhà cung cấp sẽ tự điền Base URL, Model ID và chế độ đọc ảnh phù hợp.',
    options: [
      {
        name: 'Google Gemini',
        tag: 'Khuyên dùng',
        when: 'Đọc ảnh trực tiếp qua Vision API, phản hồi nhanh, dùng được với key AI Studio hoặc gói $10 credit Google Cloud.',
      },
      {
        name: 'Beeknoee (DeepSeek)',
        when: 'Dùng khi bạn có sẵn key Beeknoee. Nhiều model DeepSeek chỉ nhận văn bản nên hệ thống sẽ dùng VLM cục bộ đọc ảnh trước.',
      },
      {
        name: 'OpenAI-compatible tùy chỉnh',
        when: 'Dùng cho OpenAI, OpenRouter, vLLM, LM Studio hoặc server riêng tương thích đường dẫn /v1/chat/completions.',
      },
    ],
  },

  apiVisionMode: {
    label: 'Chế độ đọc ảnh API',
    title: 'Chọn cách đưa ảnh vào giám khảo API',
    options: [
      {
        name: 'Chỉ Vision API',
        tag: 'Khuyên dùng cho Gemini',
        when: 'Gửi thẳng ảnh gốc lên API. Giữ rõ chữ nhỏ và chi tiết trên ảnh, đồng thời không phải nạp thêm VLM phụ trên GPU ở bước phân xử.',
      },
      {
        name: 'Tự động (Fallback VLM cục bộ)',
        when: 'Ưu tiên gửi ảnh thẳng cho API; nếu server báo không hỗ trợ ảnh thì tự chuyển sang VLM trên máy đọc hộ. Hợp với endpoint trung gian chưa rõ năng lực vision.',
      },
      {
        name: 'VLM cục bộ đọc ảnh + API phân tích',
        when: 'Dùng model trên máy mô tả ảnh trước rồi chỉ gửi phần chữ lên API. Cần bật khi dùng model chỉ nhận text (như DeepSeek-R1/V3) hoặc khi bạn không muốn tải ảnh lên cloud.',
      },
    ],
  },

  apiBaseUrl: {
    label: 'API Base URL',
    title: 'Địa chỉ endpoint API chuẩn OpenAI',
    summary: 'Tự điền theo Nhà cung cấp ở trên. Chỉ cần sửa khi bạn tự dựng server hoặc đi qua proxy riêng.',
    options: [
      {
        name: 'Google Gemini (mặc định)',
        tag: 'Điền sẵn',
        when: 'Giữ nguyên https://generativelanguage.googleapis.com/v1beta/openai để gọi thẳng Gemini API.',
      },
      {
        name: 'Server cục bộ hoặc dịch vụ khác',
        when: 'Nhập URL gốc kết thúc bằng /v1, ví dụ http://127.0.0.1:11434/v1 cho Ollama hoặc https://openrouter.ai/api/v1 cho OpenRouter.',
      },
    ],
  },

  apiModel: {
    label: 'Model ID',
    title: 'Gợi ý chọn Model ID',
    options: [
      {
        name: 'gemini-flash-latest',
        tag: 'Mặc định · Tự dự phòng',
        when: 'Luôn trỏ sang bản Gemini Flash ổn định mới nhất. Nếu model bạn nhập (như gemini-2.5-flash) bị Google đóng băng hoặc trả HTTP 404, hệ thống sẽ tự dò và chuyển sang model Flash/Flash-Lite cùng phân khúc chi phí.',
      },
      {
        name: 'gemini-2.5-pro',
        tag: 'Suy luận sâu',
        when: 'Dùng khi cần bắt kỹ hơn trên các câu đếm, quan hệ không gian hoặc đoạn trả lời dài (chạy chậm và tốn quota hơn Flash).',
      },
    ],
    tip: 'Với nhà cung cấp khác, điền đúng mã model mà dịch vụ đó cung cấp.',
  },

  apiKey: {
    label: 'API Key',
    title: 'Cách nhập và giữ kín API Key',
    summary: 'Key nhập ở đây chỉ truyền tạm qua biến môi trường cho tiến trình worker hiện tại, không lưu vào MongoDB, file kết quả hay Git.',
    options: [
      {
        name: 'Nhập trực tiếp trên web',
        when: 'Tiện khi cần thử nhanh một lượt hoặc đổi key tạm trong phiên làm việc.',
      },
      {
        name: 'Đặt trong file .env (GEMINI_API_KEY / MMHAL_API_KEY)',
        tag: 'Tiện dùng lâu dài',
        when: 'Để trống ô này, web sẽ tự lấy key từ .env. Hợp nếu bạn chạy nhiều lượt liên tiếp trên cùng một máy.',
      },
    ],
  },

  detectActions: {
    label: 'Phạm vi nút kiểm tra',
    title: 'Nên bấm nút kiểm tra nào?',
    options: [
      {
        name: 'Chỉ kiểm tra mẫu đang xem',
        tag: 'Thử nhanh (~15–30 giây)',
        when: 'Bấm thử nút này trước sau khi đổi chế độ hoặc nhập API key mới để xem pipeline chạy ổn chưa.',
      },
      {
        name: 'Kiểm tra theo số lượng (5–10 mẫu)',
        when: 'Hợp khi bạn muốn chạy lô nhỏ để xem kết quả từng đợt hoặc kiểm soát chi phí API.',
      },
      {
        name: 'Kiểm tra toàn bộ mẫu còn lại',
        when: 'Chạy nốt mọi mẫu chưa detect trong lượt này. Các mẫu đã có kết quả từ trước sẽ được bỏ qua tự động.',
      },
    ],
  },

  runPicker: {
    label: 'Lượt chạy',
    title: 'Chọn lượt benchmark đã lưu',
    summary: 'Hệ thống tự phân tích bản chất dữ liệu của từng lượt chạy để chia vào đúng nhóm Detector — kể cả với dataset mới trên Hugging Face không mang tên MMHal hay HallusionBench.',
    options: [
      {
        name: 'Tri-Jury v1 · Câu hỏi mở có ảnh',
        tag: 'Tự nhận diện câu hỏi mở',
        when: 'MMHal-Bench và mọi dataset câu hỏi mở có ảnh tương tự (AMBER-gen, LLaVA-Bench, bộ tự tạo). Tự chạy Hội đồng 3 họ + GroundingDINO với GPU cục bộ, GPU Cloud hoặc API.',
      },
      {
        name: 'HallusionBench · Cặp ảnh nhị phân',
        tag: 'Tự nhận diện cặp ảnh Yes/No',
        when: 'HallusionBench và mọi dataset Yes/No có cấu trúc đối chứng cặp ảnh (pair_key / ảnh gốc vs ảnh sửa / mẫu v=0). Chạy 0% dùng đáp án chuẩn (D1 + D2 + OCR v2 + U5).',
      },
      {
        name: 'Protocol tasks-v1 · Trắc nghiệm / Nhị phân đơn',
        when: 'Các dataset trắc nghiệm (MMMU-Pro) hoặc Yes/No đơn lẻ có đáp án chuẩn (POPE, HOPE) dùng đối chiếu giao thức tức thì.',
      },
    ],
  },

  architectureFilter: {
    label: 'Phân loại kiến trúc phát hiện',
    title: 'Cổng tự động nhận diện theo bản chất dữ liệu',
    summary: 'Bạn không cần tự chọn loại detector: hệ thống tự đọc cấu trúc câu hỏi, cặp ảnh và đầu ra để định tuyến vào đúng kiến trúc phù hợp.',
    options: [
      {
        name: 'Tri-Jury v1 (Câu hỏi mở có ảnh)',
        tag: 'MMHal & dataset câu hỏi mở',
        when: 'Tự áp dụng cho MMHal-Bench và bất kỳ dataset câu hỏi mở có ảnh nào (không có đáp án trắc nghiệm / không phải cặp Yes-No).',
      },
      {
        name: 'HallusionBench (Cặp ảnh nhị phân)',
        tag: '0% dùng GT',
        when: 'Tự áp dụng cho HallusionBench và bất kỳ dataset Yes/No nào có nhóm cặp ảnh đối chứng (pair_key) hoặc mẫu chỉ văn bản v=0.',
      },
      {
        name: 'Protocol tasks-v1',
        when: 'Tự áp dụng cho dataset trắc nghiệm (A/B/C/D), Yes/No đơn lẻ có đáp án chuẩn (POPE, HOPE) hoặc bộ hỗn hợp.',
      },
    ],
  },

  benchmarkSource: {
    label: 'Nguồn benchmark',
    title: 'Chọn Hugging Face hay Cấu hình cục bộ?',
    options: [
      {
        name: 'Hugging Face',
        when: 'Dùng khi muốn tìm model hoặc dataset mới trên Hub, tự khớp cột dữ liệu hoặc gửi lượt chạy lên Kaggle.',
      },
      {
        name: 'Cấu hình cục bộ',
        when: 'Dùng khi chạy nhanh các model và dataset đã tải sẵn trên máy mà không cần tìm kiếm lại trên mạng.',
      },
    ],
  },

  scopeMode: {
    label: 'Phạm vi mẫu',
    title: 'Chọn phạm vi mẫu phù hợp với mục đích chạy',
    options: [
      {
        name: 'N mẫu đầu tiên',
        tag: 'Thử nhanh',
        when: 'Dùng để kiểm tra model và adapter có chạy ổn không (nên thử 3–8 mẫu trước khi chạy lô lớn).',
      },
      {
        name: 'Ngẫu nhiên (+ Seed)',
        tag: 'Lấy mẫu đều',
        when: 'Tránh lệch theo thứ tự đầu/cuối dataset. Giữ cùng một số Seed để các model khác nhau chạy trên đúng một tập mẫu.',
      },
      {
        name: 'Theo khoảng',
        when: 'Chia dataset lớn thành từng đợt liên tiếp (ví dụ 1–50 rồi 51–100) để dễ theo dõi.',
      },
      {
        name: 'Danh sách vị trí',
        when: 'Chạy lại đúng vài mẫu lỗi hoặc cần soi kỹ (ví dụ 1-5, 11, 73, 86).',
      },
      {
        name: 'Toàn bộ',
        tag: 'Chạy chính thức',
        when: 'Chạy đủ 100% dataset để lấy số liệu báo cáo cuối cùng.',
      },
    ],
  },

  hubProtocol: {
    label: 'Giao thức chấm',
    title: 'Chọn cách chấm khớp với dạng câu hỏi',
    options: [
      {
        name: 'Có / Không (Yes/No)',
        when: 'Dùng cho bộ câu hỏi nhị phân như POPE hay HallusionBench có cột đáp án Yes/No.',
      },
      {
        name: 'Câu hỏi mở theo rubric MMHal',
        when: 'Dùng cho tập hỏi đáp tự do có cột image_content để chấm điểm và rà ảo giác chi tiết.',
      },
      {
        name: 'Chỉ suy luận',
        when: 'Chỉ sinh câu trả lời mà không tự chấm điểm. Hợp khi dataset chưa có đáp án chuẩn hoặc bạn muốn tự kiểm định sau.',
      },
    ],
  },

  hubExecution: {
    label: 'Nơi chạy',
    title: 'Nên chọn GPU cục bộ, GPU Cloud hay Mô hình API?',
    options: [
      {
        name: 'GPU cục bộ',
        tag: 'Trực tiếp trên máy',
        when: 'Chạy ngay bằng GPU của máy này. Hợp với model nhẹ (SmolVLM2, Qwen3-VL-4B) hoặc lô ít mẫu.',
      },
      {
        name: 'GPU Cloud (Kaggle 1-Click / Google Colab)',
        tag: 'Cho model nặng · 0% GPU máy',
        when: 'Chọn GPU Tesla T4 x2 hoặc P100 ngay trên web để chạy tự động 1-Click trên Kaggle (không cần cài CLI/MongoDB), hoặc mở nhanh Google Colab Live GPU.',
      },
      {
        name: 'Mô hình API',
        tag: 'Không cần tải weights',
        when: 'Chấm trực tiếp năng lực của Gemini / GPT / DeepSeek Vision API trên chính dataset Hub đã chọn.',
      },
    ],
  },

  caseFilters: {
    label: 'Bộ lọc kết luận',
    title: 'Cách lọc nhanh danh sách ca',
    options: [
      {
        name: 'Có ảo giác / Mâu thuẫn',
        tag: 'Nên xem trước',
        when: 'Với Tri-Jury v1, đây là các mẫu hội đồng kết luận Có ảo giác (≥ 2/3 phiếu). Mở trước để xem trích dẫn mâu thuẫn và hộp tọa độ GroundingDINO trên ảnh.',
      },
      {
        name: 'Không ảo giác / Hỗ trợ',
        when: 'Với Tri-Jury v1, đây là các mẫu hội đồng kết luận Không ảo giác (≥ 2/3 phiếu sạch, bao gồm cả câu trả lời đúng và câu từ chối thận trọng).',
      },
      {
        name: 'Chưa kiểm tra / Lỗi kỹ thuật',
        when: 'Tìm nhanh mẫu chưa detect hoặc mẫu bị lỗi API/model ở Slot 3 để chạy bổ sung mà không phải chạy lại vòng 1.',
      },
    ],
  },

  evaluationFilter: {
    label: 'Lọc theo kết quả đối chiếu',
    title: 'Ý nghĩa từng nhóm đối chiếu detector',
    options: [
      {
        name: 'Bắt đúng lỗi (TP)',
        when: 'Cả nhãn kiểm duyệt lẫn detector đều xác định có lỗi. Mở xem để kiểm tra độ rõ của bằng chứng giải thích.',
      },
      {
        name: 'Bỏ sót lỗi (FN)',
        tag: 'Xem để tăng Recall',
        when: 'Nhãn có lỗi nhưng detector bỏ qua hoặc chấm Đúng. Nên đọc nhóm này trước khi tìm điểm mù của thuật toán.',
      },
      {
        name: 'Báo nhầm lỗi (FP)',
        tag: 'Xem để tăng Precision',
        when: 'Câu trả lời sạch nhưng detector vẫn gắn cờ ảo giác. Xem để tìm nguyên nhân báo nhầm.',
      },
      {
        name: 'Chưa kết luận',
        when: 'Các mẫu detector để trạng thái Chưa rõ thay vì ép ra kết luận.',
      },
    ],
  },

  d05Version: {
    label: 'Phiên bản detector D03',
    title: 'So sánh hai phiên bản detector trong báo cáo D05',
    options: [
      {
        name: 'D03 v2',
        tag: 'Bản mới hơn',
        when: 'Bản sau khi mở rộng kiểm tra thị giác. Xem để kiểm tra mức tăng Recall và tỷ lệ ca có kết luận.',
      },
      {
        name: 'D03 v1',
        tag: 'Mốc trước',
        when: 'Bản mốc cũ dùng để đối chiếu xem từng mẫu đã đổi kết quả thế nào giữa hai phiên bản.',
      },
    ],
  },

  b06JudgeMode: {
    label: 'Cách chấm điểm MMHal (B06)',
    title: 'Chọn 1 trong 3 nguồn chạy mô hình giám khảo B06',
    summary: 'Bộ chấm đối chiếu câu trả lời với đáp án tham chiếu và danh sách image_content theo rubric MMHal-Bench gốc.',
    options: [
      {
        name: 'Mô hình API',
        tag: 'Nhanh · 0% GPU',
        when: 'Tự động gửi từng mẫu sang Gemini Flash/Pro hoặc endpoint chuẩn OpenAI để chấm nhanh cả 96 mẫu.',
      },
      {
        name: 'GPU Cloud (Kaggle / Google Colab)',
        tag: 'Miễn phí · 0% GPU máy',
        when: 'Chạy mô hình giám khảo mã nguồn mở (Qwen3-VL-4B, InternVL3.5-8B, Gemma-4-12B) ngay trên GPU Colab/Kaggle.',
      },
      {
        name: 'GPU cục bộ',
        tag: 'Offline · Trên máy',
        when: 'Chạy model đã tải sẵn trên GPU/CPU của máy này mà không cần mạng hay API key.',
      },
    ],
    tip: 'Nếu vẫn muốn chấm bằng chat ngoài (GPT-6), mở mục nhập JSON thủ công ngay bên dưới.',
  },

  b06LocalJudge: {
    label: 'Mô hình giám khảo cục bộ',
    title: 'Chọn mô hình cục bộ phù hợp với cấu hình máy',
    options: [
      {
        name: 'Qwen3-VL-4B',
        tag: 'Mặc định · ~4 GB VRAM',
        when: 'Chạy nhanh, ổn định và bám rubric JSON tốt trên GPU 8 GB. Phù hợp cho hầu hết lượt chấm cục bộ.',
      },
      {
        name: 'InternVL3.5-8B (4-bit)',
        tag: '~6.5 GB VRAM',
        when: 'Đọc câu trả lời dài kỹ hơn bản 4B. Chọn khi GPU đang rảnh và bạn muốn chấm chặt hơn.',
      },
      {
        name: 'Gemma-4-12B-IT',
        tag: 'Suy luận sâu',
        when: 'Chấm kỹ trên các câu dễ lách lỗi nhờ bước suy luận nội bộ, nhưng chạy chậm hơn đáng kể so với 4B/8B.',
      },
      {
        name: 'Qwen2.5-1.5B',
        tag: 'Nhẹ · Chạy được CPU',
        when: 'Chọn khi máy không có GPU rảnh hoặc chỉ cần kiểm tra nhanh luồng chấm điểm trên vài mẫu.',
      },
    ],
  },
};
