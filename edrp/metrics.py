"""Các độ đo trong EDRP Sec. 3.1.

a[t, i] = độ chính xác (%) trên các lớp của task i, đo sau khi học xong task t.
AccLast = trung bình a[T, i] trên mọi task i (đo sau task cuối cùng).
AccAvg  = trung bình theo t của A_t, với A_t = trung bình a[t, i] trên các task i <= t.
BWT     = trung bình (a[T, i] - a[i, i]): độ chính xác của task cũ thay đổi bao nhiêu (âm = bị quên).
"""
import numpy as np


def task_accuracies(pred, y, tasks, t):
    """Một hàng của ma trận a: độ chính xác trên từng task 0..t sau khi học task t."""
    pred, y = np.asarray(pred), np.asarray(y)
    row = np.full(len(tasks), np.nan)
    for i in range(t + 1):
        in_task = np.isin(y, tasks[i])
        row[i] = (pred[in_task] == y[in_task]).mean() * 100 if in_task.any() else np.nan
    return row


def summarize(acc):
    """Tính AccLast, AccAvg, BWT từ ma trận a kích thước T x T."""
    T = acc.shape[0]
    acc_last = np.nanmean(acc[T - 1, :T])
    acc_avg = np.mean([np.nanmean(acc[t, :t + 1]) for t in range(T)])
    bwt = np.mean([acc[T - 1, i] - acc[i, i] for i in range(T - 1)]) if T > 1 else 0.0
    return dict(AccLast=float(acc_last), AccAvg=float(acc_avg), BWT=float(bwt))


def confusion(pred, y, n_classes):
    """Ma trận nhầm lẫn: hàng = nhãn thật, cột = nhãn dự đoán."""
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(pred)), 1)
    return cm
