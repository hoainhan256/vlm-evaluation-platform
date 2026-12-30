export const TOOLTIPS = {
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
    summary: 'Danh sách được chia sẵn thành 2 nhóm: Kiến trúc Tri-Jury v1 (MMHal-Bench) và Hệ thống cũ (POPE, HOPE, MMMU-Pro...).',
    options: [
      {
        name: 'Nhóm Kiến trúc Tri-Jury v1 (MMHal)',
        tag: 'Kiến trúc mới',
        when: 'Các lượt MMHal-Bench dùng Hội đồng 3 họ đoản mạch kèm hộp tọa độ GroundingDINO. Nhãn trong ngoặc vuông cho biết đã chạy bao nhiêu mẫu (API hay Cục bộ).',
      },
      {
        name: 'Nhóm Hệ thống cũ (tasks-v1)',
        when: 'Các lượt benchmark nhị phân/trắc nghiệm (POPE, HOPE, MMMU-Pro) hoặc dữ liệu mẫu dùng cơ chế đối chiếu nhãn cũ.',
      },
    ],
  },

  architectureFilter: {
    label: 'Phân loại kiến trúc phát hiện',
    title: 'Phân biệt Kiến trúc Tri-Jury v1 và Hệ thống cũ',
    options: [
      {
        name: 'Kiến trúc Tri-Jury v1',
        tag: 'Mới · MMHal-Bench',
        when: 'Lọc riêng các lượt MMHal-Bench hỗ trợ hoặc đã chạy Hội đồng 3 họ đoản mạch (Qwen3-VL-4B + InternVL3.5-8B + DINO + Gemma-4/Gemini).',
      },
      {
        name: 'Hệ thống cũ',
        when: 'Lọc các lượt chạy thuộc bộ giao thức đối chiếu nhãn/trắc nghiệm cũ (POPE, HOPE, MMMU-Pro) hoặc kết quả D03 phiên bản trước.',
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
    title: 'Nên chạy Local hay Kaggle?',
    options: [
      {
        name: 'Local',
        tag: 'Trực tiếp trên máy',
        when: 'Chạy ngay bằng GPU cục bộ. Hợp với model nhẹ (SmolVLM2, Qwen3-VL-4B) hoặc lô ít mẫu.',
      },
      {
        name: 'Kaggle',
        tag: 'Cho model nặng',
        when: 'Đẩy job sang GPU Kaggle khi máy thiếu VRAM (như Phi-4) hoặc cần chạy hàng trăm mẫu. Yêu cầu đã cấu hình MongoDB và Kaggle trên backend.',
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
    title: 'Chọn giám khảo chấm điểm thang 0–6 cho MMHal',
    summary: 'Bộ chấm đối chiếu câu trả lời với đáp án tham chiếu và danh sách image_content theo rubric MMHal-Bench gốc.',
    options: [
      {
        name: 'Gọi API giám khảo',
        tag: 'Nhanh · Dùng cloud',
        when: 'Tự động gửi từng mẫu sang Gemini 2.5 Flash/Pro hoặc endpoint chuẩn OpenAI. Hợp khi bạn muốn chấm nhanh cả 96 mẫu mà không giữ GPU cục bộ.',
      },
      {
        name: 'Mô hình giám khảo cục bộ',
        tag: 'Offline · Miễn phí',
        when: 'Chạy model đã tải sẵn trên máy để chấm điểm hoàn toàn nội bộ. Hợp khi bạn không muốn tốn phí API hoặc cần giữ dữ liệu trên máy.',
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
