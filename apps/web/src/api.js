export async function getJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) {
    throw new Error(`Không thể đọc kết quả (HTTP ${response.status}).`);
  }
  return response.json();
}
