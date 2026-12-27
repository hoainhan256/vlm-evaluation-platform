import assert from 'node:assert/strict';
import test from 'node:test';
import { TOOLTIPS } from '../src/lib/tooltips.js';

test('mọi mục tooltip hướng dẫn chọn đều có tiêu đề và tối thiểu 2 lựa chọn kèm hoàn cảnh sử dụng', () => {
  const entries = Object.entries(TOOLTIPS);
  assert.ok(entries.length >= 10);
  for (const [key, item] of entries) {
    assert.ok(item.label && item.label.trim().length > 0, `${key} thiếu label`);
    assert.ok(item.title && item.title.trim().length > 0, `${key} thiếu title`);
    assert.ok(Array.isArray(item.options) && item.options.length >= 2, `${key} cần >= 2 phương án so sánh`);
    for (const option of item.options) {
      assert.ok(option.name && option.name.trim().length > 0, `${key} có option thiếu name`);
      assert.ok(option.when && option.when.trim().length >= 20, `${key}.${option.name} thiếu mô tả khi nào nên chọn`);
    }
  }
});
