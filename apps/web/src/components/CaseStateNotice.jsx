import { statusLabels } from '../labels';

export function CaseStateNotice({ state, sample }) {
  if (state === 'failed') {
    return (
      <p className="notice error" role="alert">
        Lỗi kỹ thuật: {sample.error ?? 'không rõ nguyên nhân'}. Đây không phải kết luận của detector.
      </p>
    );
  }
  if (state === 'pending') {
    return (
      <p className="notice">
        {statusLabels[sample.status]} — chưa có câu trả lời để kiểm tra.
      </p>
    );
  }
  if (state === 'no-response') {
    return <p className="notice">Mẫu chưa có câu trả lời mô hình.</p>;
  }
  if (state === 'no-findings') {
    return (
      <p className="notice">
        Chưa có kết quả kiểm tra cho mẫu này. Đây không phải là kết luận “đúng”.
      </p>
    );
  }
  return null;
}
