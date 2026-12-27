export const TOOLTIPS = {
  mmhalBackend: {
    label: 'Phương pháp MMHal (Tri-Jury v1)',
    title: 'Chọn giám khảo phân xử cho Tri-Jury v1',
    summary: 'Cả 2 lựa chọn đều chạy cùng kiến trúc Hội đồng 3 họ (Slot 1 Qwen3-VL-4B + Slot 2 InternVL3.5-8B trên máy) và chỉ gọi Slot 3 ở ~30% ca bất đồng.',
    options: [
      {
        name: 'Gemma-4-12B cục bộ',
        tag: 'Offline · Miễn phí',
        when: 'Chọn khi muốn chạy 100% nội bộ, không tốn phí API, không gửi ảnh ra ngoài và tái lập đúng mốc kiểm định đã khóa (80.0% Recall GPT-6, 91.2% trên SmolVLM2).',
      },
      {
        name: 'Mô hình API (Gemini / OpenAI-compatible)',
        tag: 'Nhanh · Sắc bén',
        when: 'Chọn khi muốn giảm thời gian chạy Slot 3, tận dụng model đám mây mạnh hơn (Gemini 2.5 Flash/Pro) hoặc đang có gói miễn phí / $10 credit Google Cloud.',
      },
    ],
    tip: 'Kết quả của 2 chế độ được lưu ở 2 tệp sidecar riêng nên bạn có thể so sánh song song mà không ghi đè nhau.',
  },

  apiProvider: {
    label: 'Nhà cung cấp API phân xử',
    title: 'Nên chọn nhà cung cấp API nào?',
    summary: 'Chọn sẵn nhà cung cấp sẽ tự điền Base URL, Model ID và chế độ đọc ảnh phù hợp.',
    options: [
      {
        name: 'Google Gemini',
        tag: 'Khuyên dùng',
        when: 'Hỗ trợ đọc ảnh trực tiếp qua Vision API, phản hồi nhanh, tận dụng được key AI Studio hoặc gói $10 credit Google Cloud.',
      },
      {
        name: 'Beeknoee (DeepSeek)',
        when: 'Chọn khi bạn đang dùng key Beeknoee. Lưu ý nhiều model DeepSeek chỉ nhận văn bản nên hệ thống sẽ dùng VLM cục bộ đọc ảnh trước.',
      },
      {
        name: 'OpenAI-compatible tùy chỉnh',
        when: 'Chọn khi gọi tới OpenAI, OpenRouter, vLLM, LM Studio hoặc server tương thích /v1/chat/completions của riêng bạn.',
      },
    ],
  },

  apiVisionMode: {
    label: 'Chế độ đọc ảnh API',
    title: 'Chọn cách đưa nội dung ảnh vào giám khảo API',
    options: [
      {
        name: 'Chỉ Vision API',
        tag: 'Khuyên dùng cho Gemini',
        when: 'Gửi thẳng ảnh gốc lên API. Giữ nguyên chi tiết nhỏ/chữ OCR và không phải nạp thêm VLM phụ trên GPU ở bước phân xử.',
      },
      {
        name: 'Tự động (Fallback VLM cục bộ)',
        when: 'Ưu tiên gửi ảnh thẳng cho API; nếu nhà cung cấp báo không hỗ trợ ảnh thì tự chuyển sang VLM cục bộ đọc hộ. Hợp với endpoint trung gian chưa rõ năng lực vision.',
      },
      {
        name: 'VLM cục bộ đọc ảnh + API phân tích',
        when: 'Bắt buộc dùng model trên máy mô tả ảnh trước rồi chỉ gửi chữ lên API. Chọn khi model API chỉ hỗ trợ text (như DeepSeek-R1/V3) hoặc bạn không muốn gửi ảnh lên cloud.',
      },
    ],
  },

  apiBaseUrl: {
    label: 'API Base URL',
    title: 'Địa chỉ endpoint API tương thích OpenAI',
    summary: 'Tự động điền sẵn theo Nhà cung cấp ở trên; chỉ cần sửa khi bạn tự host server hoặc dùng proxy riêng.',
    options: [
      {
        name: 'Google Gemini (mặc định)',
        tag: 'Điền sẵn',
        when: 'Dùng https://generativelanguage.googleapis.com/v1beta/openai để gọi trực tiếp Gemini API theo chuẩn OpenAI.',
      },
      {
        name: 'Server cục bộ / nhà cung cấp khác',
        when: 'Nhập gốc URL kết thúc bằng /v1 (VD: http://127.0.0.1:11434/v1 cho Ollama hoặc https://openrouter.ai/api/v1 cho OpenRouter).',
      },
    ],
  },

  apiModel: {
    label: 'Model ID',
    title: 'Gợi ý chọn Model ID',
    options: [
      {
        name: 'gemini-2.5-flash',
        tag: 'Cân bằng',
        when: 'Mặc định khuyên dùng: nhanh, chi phí rất thấp, hỗ trợ suy luận (thinking) và đọc ảnh tốt cho đại đa số mẫu MMHal.',
      },
      {
        name: 'gemini-2.5-pro',
        tag: 'Suy luận sâu',
        when: 'Chọn khi cần độ chặt chẽ cao nhất trên các câu đếm, quan hệ không gian hoặc bài luận dài (chậm và tốn quota hơn Flash).',
      },
    ],
    tip: 'Với nhà cung cấp khác, nhập đúng mã model ID do nhà cung cấp đó cấp.',
  },

  apiKey: {
    label: 'API Key',
    title: 'Cách nhập và bảo mật API Key',
    summary: 'Key nhập ở đây chỉ truyền qua biến môi trường tạm cho tiến trình worker hiện tại, tuyệt đối không lưu vào MongoDB, file kết quả hay Git.',
    options: [
      {
        name: 'Nhập trực tiếp trên web',
        when: 'Tiện khi thử nhanh một lượt hoặc đổi key tạm thời trong phiên làm việc.',
      },
      {
        name: 'Cấu hình trong file .env (GEMINI_API_KEY / MMHAL_API_KEY)',
        tag: 'Khuyên dùng lâu dài',
        when: 'Tiện khi chạy nhiều lượt liên tiếp — chỉ cần để trống ô này, hệ thống sẽ tự dùng key từ .env.',
      },
    ],
  },

  detectActions: {
    label: 'Phạm vi nút kiểm tra',
    title: 'Nên bấm nút kiểm tra nào?',
    options: [
      {
        name: 'Chỉ kiểm tra mẫu đang xem',
        tag: 'Thử nhanh (~15–30s)',
        when: 'Nên bấm đầu tiên sau khi đổi chế độ hoặc nhập API key mới để xác nhận hệ thống chạy thông suốt trên 1 mẫu.',
      },
      {
        name: 'Kiểm tra theo số lượng (5–10 mẫu)',
        when: 'Phù hợp khi muốn kiểm thử lô nhỏ, kiểm soát chi phí API hoặc quan sát kết quả từng đợt.',
      },
      {
        name: 'Kiểm tra toàn bộ mẫu còn lại',
        when: 'Dùng khi đã yên tâm cấu hình và muốn chạy phủ kín toàn bộ lượt benchmark. Các mẫu đã có kết quả sẽ tự động được bỏ qua.',
      },
    ],
  },

  runPicker: {
    label: 'Lượt chạy',
    title: 'Chọn lượt benchmark đã lưu',
    summary: 'Mỗi lượt chạy lưu cố định cặp (Dataset · Model · số mẫu đã có đầu ra · mã run_id).',
    options: [
      {
        name: 'Lượt có đủ đầu ra (VD: 96/96 mẫu)',
        when: 'Chọn khi muốn xem thống kê tổng hợp đầy đủ hoặc chạy Detect phủ kín toàn bộ tập.',
      },
      {
        name: 'Lượt thử nghiệm nhỏ (3–10 mẫu)',
        when: 'Chọn khi muốn kiểm tra nhanh định dạng câu trả lời hoặc thử cấu hình detector mới.',
      },
    ],
  },

  benchmarkSource: {
    label: 'Nguồn benchmark',
    title: 'Chọn Hugging Face hay Cấu hình cục bộ?',
    options: [
      {
        name: 'Hugging Face',
        when: 'Chọn khi muốn tìm và ghép bất kỳ model/dataset mới nào trên Hub, kiểm tra tương thích cột dữ liệu thật hoặc đẩy sang Kaggle chạy.',
      },
      {
        name: 'Cấu hình cục bộ',
        when: 'Chọn khi chạy nhanh các model và dataset đã tải sẵn trên máy (ổn định, không cần tìm kiếm lại trên mạng).',
      },
    ],
  },

  scopeMode: {
    label: 'Phạm vi mẫu',
    title: 'Cách chọn phạm vi mẫu phù hợp',
    options: [
      {
        name: 'N mẫu đầu tiên',
        tag: 'Thử luồng',
        when: 'Nhanh nhất để kiểm tra xem model và adapter chạy ổn không (nên thử 3–8 mẫu trước khi chạy lớn).',
      },
      {
        name: 'Ngẫu nhiên (+ Seed)',
        tag: 'Đánh giá mẫu đại diện',
        when: 'Tránh thiên lệch theo thứ tự dataset. Giữ cùng một giá trị Seed để nhiều model chạy trên đúng cùng một tập mẫu.',
      },
      {
        name: 'Theo khoảng',
        when: 'Chia nhỏ tập lớn thành từng lát cắt liên tiếp (VD: 1–50 rồi 51–100) để chạy theo nhiều đợt.',
      },
      {
        name: 'Danh sách vị trí',
        when: 'Chạy lại đúng các mẫu bị lỗi hoặc cần kiểm tra đặc biệt (VD: 1-5, 11, 73, 86).',
      },
      {
        name: 'Toàn bộ',
        tag: 'Chấm chính thức',
        when: 'Dùng khi lấy số liệu báo cáo đầy đủ cho toàn bộ tập dữ liệu.',
      },
    ],
  },

  hubProtocol: {
    label: 'Giao thức chấm',
    title: 'Chọn giao thức chấm theo dạng câu hỏi của dataset',
    options: [
      {
        name: 'Có / Không (Yes/No)',
        when: 'Dành cho bộ câu hỏi nhị phân như POPE, HallusionBench có cột nhãn Yes/No rõ ràng.',
      },
      {
        name: 'Câu hỏi mở theo rubric MMHal',
        when: 'Dành cho tập hỏi đáp mở có cột nhãn nội dung ảnh (image_content) để phân tích ảo giác chi tiết.',
      },
      {
        name: 'Chỉ suy luận',
        when: 'Chỉ sinh câu trả lời mà không tự chấm điểm — chọn khi dataset chưa có đáp án chuẩn hoặc bạn muốn tự kiểm định sau.',
      },
    ],
  },

  hubExecution: {
    label: 'Nơi chạy',
    title: 'Nên chạy Local hay Kaggle?',
    options: [
      {
        name: 'Local',
        tag: 'Nhanh · Trực tiếp',
        when: 'Chạy ngay trên GPU của máy hiện tại. Hợp với model gọn nhẹ (SmolVLM2, Qwen3-VL-4B) hoặc lô ít mẫu.',
      },
      {
        name: 'Kaggle',
        tag: 'Cho model nặng',
        when: 'Đẩy job lên worker GPU Kaggle. Hợp khi máy không đủ VRAM (VD: Phi-4) hoặc chạy lô hàng trăm mẫu. Cần cấu hình MongoDB và Kaggle trên backend.',
      },
    ],
  },

  caseFilters: {
    label: 'Bộ lọc kết luận',
    title: 'Cách dùng bộ lọc ca để rà soát nhanh',
    options: [
      {
        name: 'Nghi có ảo giác',
        tag: 'Ưu tiên xem trước',
        when: 'Lọc các mẫu bị detector gắn cờ mâu thuẫn với ảnh để kiểm tra trích dẫn đối lập và khung tọa độ GroundingDINO.',
      },
      {
        name: 'Thiếu dữ kiện / Chưa kết luận',
        when: 'Gồm câu model từ chối trả lời hoặc ca có 1/3 giám khảo nghi ngờ bị 2/3 bác bỏ. Không đồng nghĩa câu trả lời đúng — nên kiểm lại khi cần độ chắc chắn cao.',
      },
      {
        name: 'Ảnh hỗ trợ',
        when: 'Các câu trả lời đã qua kiểm chứng mà không phát hiện mâu thuẫn thị giác.',
      },
      {
        name: 'Chưa kiểm tra / Lỗi',
        when: 'Tìm nhanh mẫu còn sót chưa detect hoặc gặp lỗi kỹ thuật để chạy bổ sung.',
      },
    ],
  },

  evaluationFilter: {
    label: 'Lọc theo kết quả đối chiếu',
    title: 'Ý nghĩa các nhóm đối chiếu detector',
    options: [
      {
        name: 'Bắt đúng lỗi (TP)',
        when: 'Nhãn kiểm duyệt có lỗi và detector đã bắt trúng — xem để kiểm chứng chất lượng bằng chứng giải thích.',
      },
      {
        name: 'Bỏ sót lỗi (FN)',
        tag: 'Cần soi để tăng Recall',
        when: 'Nhãn có lỗi nhưng detector bỏ qua hoặc gắn nhãn Đúng — ưu tiên đọc khi muốn tìm điểm mù của thuật toán.',
      },
      {
        name: 'Báo nhầm lỗi (FP)',
        tag: 'Cần soi để tăng Precision',
        when: 'Câu trả lời sạch nhưng detector gắn cờ ảo giác — đọc để kiểm tra nguyên nhân báo nhầm.',
      },
      {
        name: 'Chưa kết luận',
        when: 'Các mẫu detector giữ trạng thái thận trọng (uncertain) thay vì đoán bừa.',
      },
    ],
  },

  d05Version: {
    label: 'Phiên bản detector D03',
    title: 'So sánh phiên bản detector trong báo cáo D05',
    options: [
      {
        name: 'D03 v2',
        tag: 'Bản nâng cấp',
        when: 'Xem chi tiết phiên bản sau khi mở rộng kiểm tra thị giác để đánh giá mức cải thiện Recall và tỷ lệ bao phủ.',
      },
      {
        name: 'D03 v1',
        tag: 'Mốc trước',
        when: 'Xem lại bản mốc trước để đối chiếu trực tiếp những mẫu đã chuyển trạng thái giữa hai phiên bản.',
      },
    ],
  },
};
