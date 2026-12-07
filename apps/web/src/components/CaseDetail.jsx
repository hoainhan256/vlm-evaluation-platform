import { caseState } from '../lib/cases';
import { statusLabels } from '../labels';
import { CaseStateNotice } from './CaseStateNotice';
import { FindingCard } from './FindingCard';

function SampleImage({ imageRef, question }) {
  if (!imageRef) {
    return <div className="image-placeholder">Mẫu chỉ có văn bản, không có ảnh.</div>;
  }
  if (!imageRef.startsWith('/demo/')) {
    return <div className="image-placeholder">Ảnh chưa có bản xem trước.</div>;
  }
  return <img src={imageRef} alt={`Hình minh họa cho câu hỏi: ${question}`} />;
}

export function CaseDetail({ sample }) {
  if (!sample) {
    return <p>Chưa có ca để hiển thị.</p>;
  }

  const state = caseState(sample);

  return (
    <article className="detail">
      <div className="detail-title">
        <kbd>{sample.sample_id}</kbd>
        <span>{statusLabels[sample.status]}</span>
      </div>

      <h2>{sample.question}</h2>

      <div className="sample-body">
        <SampleImage imageRef={sample.image_ref} question={sample.question} />
        <div>
          <h3>Câu trả lời mô hình</h3>
          <p>{sample.response ?? 'Chưa có đầu ra.'}</p>

          <h3>Tham chiếu</h3>
          <p>{sample.reference ?? 'Chưa có tham chiếu.'}</p>

          {sample.evaluation && (
            <>
              <h3>Kết quả chấm</h3>
              {typeof sample.evaluation.result?.score === 'number' ? (
                <p>
                  {sample.evaluation.result.score}
                  {sample.evaluation.result.maximum
                    ? ` / ${sample.evaluation.result.maximum}`
                    : ''}
                </p>
              ) : (
                <pre>{JSON.stringify(sample.evaluation.result, null, 2)}</pre>
              )}
            </>
          )}

          {sample.metadata && Object.keys(sample.metadata).length > 0 && (
            <>
              <h3>Metadata</h3>
              <pre>{JSON.stringify(sample.metadata, null, 2)}</pre>
            </>
          )}
        </div>
      </div>

      <h3>Phát hiện theo mẫu</h3>
      <CaseStateNotice state={state} sample={sample} />

      {sample.verdict === 'uncertain' && (
        <p className="notice">
          Detector chưa đủ căn cứ để kết luận. Trạng thái này không có nghĩa là ca đúng.
        </p>
      )}

      {sample.findings.length > 0 &&
        sample.findings.map((finding, index) => (
          <FindingCard
            key={`${finding.detector_id}-${index}`}
            finding={finding}
          />
        ))}
    </article>
  );
}
