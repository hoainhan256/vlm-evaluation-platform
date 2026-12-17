import { planFor, labels } from '../../../../shared/tasks.mjs';
import { useState } from 'react';
import { caseState } from '../lib/cases';
import { statusLabels } from '../labels';
import { CaseStateNotice } from './CaseStateNotice';
import { FindingCard } from './FindingCard';

function SampleImage({ imageRef, imageUrl, question, unavailable }) {
  const [broken, setBroken] = useState(false);
  if (!imageRef) {
    return <div className="image-placeholder">{unavailable || 'Mẫu không có ảnh xem trước.'}</div>;
  }
  if (broken || (!imageUrl && !imageRef.startsWith('/demo/'))) {
    return <div className="image-placeholder">Ảnh chưa có bản xem trước.</div>;
  }
  return <img src={imageUrl || imageRef} onError={() => setBroken(true)} alt={`Ảnh cho câu hỏi: ${question}`} />;
}

export function CaseDetail({ sample, imageUrl, detectionError }) {
  if (!sample) {
    return <p>Chưa có ca để hiển thị.</p>;
  }

  const state = caseState(sample);
  const mmmu = Array.isArray(sample.metadata?.options);
  const score = sample.evaluation?.result;

  return (
    <article className="detail">
      <div className="detail-title">
        <kbd>{sample.sample_id}</kbd>
        <span>{statusLabels[sample.status]}</span>
      </div>

      <h2>{sample.question}</h2>

      <div className="sample-body">
        <div>
          <SampleImage key={imageUrl || sample.image_ref} imageRef={sample.image_ref} imageUrl={imageUrl}
            question={sample.question} unavailable={sample.metadata?.image_unavailable} />
          {mmmu && sample.metadata.image_count > 1 && <p>Ảnh xem trước ghép từ {sample.metadata.image_count} ảnh của câu hỏi.</p>}
        </div>
        <div>
          {mmmu && <><h3>Các lựa chọn</h3><ol type="A">
            {sample.metadata.options.map((option, index) => <li key={index}>{option}</li>)}
          </ol></>}
          <h3>Câu trả lời mô hình</h3>
          <p>{sample.response ?? 'Chưa có đầu ra.'}</p>

          <h3>Tham chiếu</h3>
          <p>{sample.reference ?? 'Chưa có tham chiếu.'}</p>

          {sample.evaluation && (
            <>
              <h3>Kết quả chấm</h3>
              {mmmu ? (
                <p>{score.prediction ? (score.is_correct ? 'Đúng' : 'Sai') : 'Đầu ra không đúng định dạng lựa chọn.'}</p>
              ) : typeof score?.score === 'number' ? (
                <p>
                  {score.score}
                  {score.maximum ? ` / ${score.maximum}` : ''}
                </p>
              ) : (
                <pre>{JSON.stringify(score, null, 2)}</pre>
              )}
            </>
          )}

          {!mmmu && sample.metadata && Object.keys(sample.metadata).length > 0 && (
            <>
              <h3>Metadata</h3>
              <pre>{JSON.stringify(sample.metadata, null, 2)}</pre>
            </>
          )}
        </div>
      </div>

      <><h3>Phát hiện theo mẫu</h3>
        {sample.findings.length > 0 && <p>{planFor(sample).tasks.map((task) => labels[task]).join(' · ')}</p>}
        {detectionError
          ? <p className="notice error" role="alert">Lỗi kỹ thuật khi detect: {detectionError}</p>
          : <CaseStateNotice state={state} sample={sample} />}
      </>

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
