# 需要你本人点一下的事（2026-12-05）

## 1. Ko-fi：已完成上架

免费档和 Pro 档都已上线：

- 免费 Kit v2.2（$0+ / PWYW）：`https://ko-fi.com/s/2b17a6f6aa`
- Pro Pack $19（PWYW 已关）：`https://ko-fi.com/s/ba9ca16126`
- 网站 Pro 卡片已接上商品链接，`config.js` → `proPackCta.url`。

接下来的定价实验（不急着做）：

- 72 小时后把 Pro 从 $19 改 $29；
- 如果 100 次免费下载后 Pro 点击仍为 0，再考虑给免费档加 $3 最低价，不要先砍免费入口；
- 免费 `sold` 数字包含 $0 领取，收入只看 Ko-fi Payments / PayPal 实收。

## 2. GitHub Issue #1 回复

已完成：2026-12-05 已在 Issue #1 回复实现说明。

## 3. 站点

已提交并推送 `main`，GitHub Pages 已部署。线上包含 GoatCounter 事件、RunPod/OpenRouter 非返佣 disclosure、Pro Pack 卡片。测试 8/8 通过。

## 4. 不要把免费下载当收入

Ko-fi 的 `sold` 数字包含 $0 领取。汇报收入只看 Ko-fi Payments / PayPal 实收。
