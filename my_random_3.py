import numpy as np
import matplotlib.pyplot as plt

# 中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei',
                                   'PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 基础参数
np.random.seed(2024)
N_GROUPS = 5
N_POINTS = 50
AMP_RATIO_RANGE = (0.15, 0.20)
CONNECT_RANGE = (0.85, 1.20)
WINDOW_SIZE = 5
YELLOW_LW = 1.0


def generate_series(n, start_val=None):
    if start_val is None:
        start_val = np.random.uniform(10, 20)
    x = np.arange(n)
    for _ in range(3000):
        slope = np.random.uniform(0.02, 0.06) * start_val
        r = np.random.uniform(*AMP_RATIO_RANGE)
        mean_est = start_val + slope * (n - 1) / 2.0

        t = np.linspace(0, 2 * np.pi, n)
        wave = (
            0.50 * np.sin(np.random.uniform(2, 4) * t + np.random.uniform(0, 2 * np.pi)) +
            0.30 * np.sin(np.random.uniform(4, 7) * t + np.random.uniform(0, 2 * np.pi)) +
            0.20 * np.random.normal(0, 1, n)
        )
        wave -= wave.mean()
        max_abs = np.max(np.abs(wave))
        if max_abs == 0:
            continue
        wn = wave / max_abs

        denom = 1.0 + r * wn[0]
        if denom <= 0.1:
            continue
        A = r * mean_est / denom

        y = start_val + slope * x + A * wn
        y -= (y[0] - start_val)

# 判断生成条件
        coef = np.polyfit(x, y, 1)[0]
        if coef > 0.01 * start_val and y[-1] > y[0]:
            return y, A / y.mean(), A, start_val
    raise RuntimeError("生成失败")


def window_maxima(y, w=WINDOW_SIZE):
    xs, ys = [], []
    for start in range(0, len(y), w):
        block = y[start:start + w]
        if len(block) == 0:
            continue
        idx = start + int(np.argmax(block))
        xs.append(idx + 1)
        ys.append(y[idx])
    return np.array(xs), np.array(ys)


def compute_D_D1(y):
    """
    相邻点差 Δ = a_{i+1} - a_i：
      Δ > 0 累加到 B；Δ < 0 累加到 C。
    每一步比较 |C| 与 |B|：
      |C| > |B| → B+C 记为 D
      |C| < |B| → B+C 记为 D1
    """
    B = 0.0
    C = 0.0
    D_vals, D1_vals = [], []

    for i in range(1, len(y)):
        delta = y[i] - y[i - 1]
        if delta > 0:
            B += delta
        elif delta < 0:
            C += delta

        if abs(C) > abs(B):
            D_vals.append(B + C)
        else:
            D1_vals.append(B + C)

    return D_vals, D1_vals


# 生成 5 组，组间按 85%~120% 衔接
groups = []
next_start = None
connect_ratios = []

for i in range(N_GROUPS):
    y, r, A, sv = generate_series(N_POINTS, next_start)
    groups.append((y, r, A, sv))
    if i < N_GROUPS - 1:
        ratio = np.random.uniform(*CONNECT_RANGE)
        connect_ratios.append(ratio)
        next_start = y[-1] * ratio

# ---------- 首尾拼接 ----------
all_y = np.concatenate([g[0] for g in groups])
x_all = np.arange(1, len(all_y) + 1)

group_ranges = []
offset = 0
for g in groups:
    group_ranges.append((offset, offset + len(g[0])))
    offset += len(g[0])

# ---------- 预计算每组 D / D1 总和 ----------
group_stats = []
for y, r, A, sv in groups:
    D_vals, D1_vals = compute_D_D1(y)
    group_stats.append((sum(D_vals), sum(D1_vals)))

# ---------- 一张图 ----------
fig, ax = plt.subplots(figsize=(24, 6))
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

for i, (s, e) in enumerate(group_ranges):
    y_group = all_y[s:e]
    x_group = x_all[s:e]
    r = groups[i][1]

    ax.plot(x_group, y_group, 'o-', color=colors[i], linewidth=1.2,
            markersize=3, alpha=0.85,
            label=f'第{i+1}组（振幅≈{r*100:.1f}%）')

    if s > 0:
        ax.axvline(x_group[0], color='gray', linestyle=':', alpha=0.6)

    xm, ym = window_maxima(y_group, WINDOW_SIZE)
    ax.plot(xm + s, ym, 's-', color='gold', linewidth=YELLOW_LW,
            markersize=5, markeredgecolor='orange',
            label=f'每{WINDOW_SIZE}次最大值' if i == 0 else None)

# 底部留白
y_lo, y_hi = ax.get_ylim()
pad = 0.22 * (y_hi - y_lo)
ax.set_ylim(y_lo - pad, y_hi)

# 顶部标注
ylim_top = ax.get_ylim()[1]
for i, (s, e) in enumerate(group_ranges):
    ax.text((x_all[s] + x_all[e - 1]) / 2, ylim_top * 0.98,
            f'第{i+1}组', ha='center', va='top', fontsize=11,
            color=colors[i], fontweight='bold')

# 每组正下方显示 D / D1 和
y_text = y_lo - pad * 0.55
for i, (s, e) in enumerate(group_ranges):
    mid_x = (x_all[s] + x_all[e - 1]) / 2
    sum_D, sum_D1 = group_stats[i]
    ax.text(mid_x, y_text,
            f'第{i+1}组\nD和={sum_D:.2f}\nD1和={sum_D1:.2f}',
            ha='center', va='center', fontsize=9,
            color=colors[i], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25',
                      fc='white', ec=colors[i], alpha=0.85))

ax.set_title(f'5 组随机数（每组50点；组内上升+振幅15%~20%；黄色线=每{WINDOW_SIZE}次最大值）',
             fontsize=14)
ax.set_xlabel('序号（全序列 1~250）')
ax.set_ylabel('随机数值')
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc='upper left', ncol=2)

plt.tight_layout()
plt.savefig('random_series_single.png', dpi=150)
plt.show()

# 打印信息
for i, (y, r, A, sv) in enumerate(groups):
    print(f'第 {i+1} 组: 开始={y[0]:.2f}, 结束={y[-1]:.2f}, '
          f'振幅≈{r*100:.1f}%')
    xm, ym = window_maxima(y, WINDOW_SIZE)
    print(f'   每{WINDOW_SIZE}次最大值: {[f"{v:.2f}" for v in ym]}')
    sum_D, sum_D1 = group_stats[i]
    print(f'   D 总和={sum_D:.2f}, D1 总和={sum_D1:.2f}, '
          f'D+D1 总和={sum_D + sum_D1:.2f}')

for i, ratio in enumerate(connect_ratios):
    print(f'组{i+1}→组{i+2} 衔接比例 = {ratio:.3f}')