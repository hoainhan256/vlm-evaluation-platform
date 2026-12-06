export function formatMetric(metric) {
  const value = metric.value.toLocaleString('vi-VN', { maximumFractionDigits: 2 });
  if (metric.unit === 'ratio') {
    return metric.value.toLocaleString('vi-VN', {
      style: 'percent',
      maximumFractionDigits: 2,
    });
  }
  return metric.maximum ? `${value} / ${metric.maximum}` : value;
}
