---
doc_id: POL-SYS-01
title: 同一订单重复提交售后工单与并发防重处理规则
category: GENERAL
effective_date: 2026-01-01
status: ACTIVE
---

# 工单幂等防重与状态互斥规则
1. 同一笔订单在同一时刻最多仅允许存在 **1 张处于处理中（`PENDING_APPROVAL` 或 `APPROVED`）** 的售后工单。
2. 当订单已处于 `AFTER_SALE_PENDING` 或 `REFUNDED` 状态时，系统拒绝新建重复退款单（错误码：`SYS-IDEMP-409`），直接向顾客展示已有工单编号与当前审批进度。
