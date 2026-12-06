/** Lỗi từ backend (giả lập hoặc HTTP). `status` theo mã HTTP để UI xử lý thống nhất. */
export class ApiError extends Error {
  constructor(message, { status = 500, details = null } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}
