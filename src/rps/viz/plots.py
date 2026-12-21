from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

def plot_history0(histories, model):
    loss, acc, val_loss, val_acc = zip(*histories[model])
    val_acc = [num.item() for num in val_acc]
    plt.figure(figsize=(15, 9))
    plt.plot(loss, label="train_loss")
    plt.plot(val_loss, label="val_loss")
    plt.plot(acc, label="train_acc")
    plt.plot(val_acc, label="val_acc")
    plt.legend(loc='best')
    plt.xlabel("epochs")
    plt.ylabel("loss and acc")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_history(histories: dict, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, h in histories.items():
        t_loss, t_acc, v_loss, v_acc = zip(*h)
        axes[0].plot(v_loss, label=f"{name} val")
        axes[0].plot(t_loss, "--", label=f"{name} train")
        axes[1].plot([float(a) for a in v_acc], label=name)
    axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
    axes[1].set(title="Val accuracy", xlabel="epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_timings(times, out_path, title):
    names   = list(times.keys())
    means   = np.array([times[k]["mean"]   * 1000 for k in names])
    stds    = np.array([times[k]["std"]    * 1000 for k in names])
    medians = np.array([times[k]["median"] * 1000 for k in names])
    
    # сортировка по среднему — рейтинг виден сразу
    order   = np.argsort(means)
    names_s, means_s, stds_s, medians_s = (
        [names[i] for i in order], means[order], stds[order], medians[order]
    )
    ypos = np.arange(len(names_s))
    
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, max(4, len(names) * 0.5)),
        gridspec_kw={"width_ratios": [3, 1]}, sharey=True,
    )
    
    # --- слева: среднее ± std + медиана ---
    ax1.errorbar(means_s, ypos, xerr=stds_s, fmt='o', color='C0',
                 capsize=6, elinewidth=2, capthick=2, markersize=8,
                 label='Среднее ± std')
    ax1.scatter(medians_s, ypos, marker='D', color='C1',
                s=60, zorder=5, label='Медиана')
    # вертикальные засечки на медиане, чтобы читались даже если совпала со средним
    ax1.vlines(medians_s, ypos - 0.25, ypos + 0.25, color='C1', lw=1.5)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(names_s)
    ax1.set_xlabel('Время, мс')
    ax1.set_title('Среднее ± std и медиана (сортировка по среднему)')
    ax1.grid(True, alpha=0.3, axis='x')
    ax1.legend(loc='best')
    
    # --- справа: CV% ---
    cv = np.where(means_s != 0, stds_s / means_s * 100, 0.0)
    bars = ax2.barh(ypos, cv, color='C2', alpha=0.7)
    ax2.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=8)
    ax2.set_xlabel('CV, % = std / mean')
    ax2.set_title('Относительный разброс')
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim(0, cv.max() * 1.25 if cv.max() > 0 else 1)

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
