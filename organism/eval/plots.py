"""The 3 headline charts (ORGANISM-SPEC.md section 8).

Each function takes the dataclasses eval/harness.py and eval/baselines.py
already produce (not raw JSON) and writes one PNG. All three read numbers
straight out of run_sequential_protocol's SequentialProtocolResult -- there
is no independent data path here, so a chart can never show something the
harness itself didn't measure.

Color use follows the project's dataviz skill: a fixed-order, CVD-validated
8-hue categorical palette (one slot per eval skill, never reassigned), and
the skill's reserved status colors (good/warning/critical) for the
abstain/lucky-correct/hallucinate 3-way split, since those are literally
system states, not arbitrary series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from organism.eval.baselines import BaselineBStageResult
from organism.eval.harness import PretrainingBehaviorResult, SequentialProtocolResult, ZeroShotResult
from organism.eval.skills import SKILL_GENERATORS

# Fixed categorical order -- validated for adjacent-pair CVD safety in both
# light and dark modes (references/palette.md in the dataviz skill). One
# slot per eval skill; a skill always gets the SAME color across all three
# charts and all K values, never reassigned based on what's present.
_SKILL_ORDER = list(SKILL_GENERATORS)  # canonical order, fixed at import time
_CATEGORICAL = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]
_SKILL_COLOR = {skill: _CATEGORICAL[i % len(_CATEGORICAL)] for i, skill in enumerate(_SKILL_ORDER)}

# Status colors (fixed, never reused for a series) for the 3-way behavior split.
_COLOR_ABSTAIN = "#0ca30c"  # good
_COLOR_LUCKY = "#fab219"  # warning
_COLOR_HALLUCINATE = "#d03b3b"  # critical

_GRID = "#e1e0d9"
_INK = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_SURFACE = "#fcfcfb"


def _style_axes(ax) -> None:
    ax.set_facecolor(_SURFACE)
    ax.grid(True, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_INK_MUTED)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)


def plot_retention_matrix(
    organism_result: SequentialProtocolResult,
    baseline_b_stages: Optional[list[BaselineBStageResult]] = None,
    out_path: str | Path = "runs/eval/retention_matrix.png",
) -> Path:
    """Chart 1: accuracy on each skill as later skills are taught.

    Two panels sharing one y-axis scale (never a dual-axis overlay): left is
    ORGANISM (expected flat at ~ceiling -- organs never change after
    training), right is Baseline B (expected to saw-tooth down as each new
    skill's fine-tuning overwrites what came before). If `baseline_b_stages`
    is omitted, only the ORGANISM panel is drawn.
    """
    fig, axes = plt.subplots(
        1, 2 if baseline_b_stages else 1, figsize=(12 if baseline_b_stages else 6.5, 4.8), sharey=True
    )
    fig.patch.set_facecolor(_SURFACE)
    axes = [axes] if not baseline_b_stages else list(axes)

    def _draw(ax, stage_retentions: list[dict[str, float]], stage_labels: list[str], title: str):
        skills_seen = [s for s in _SKILL_ORDER if any(s in r for r in stage_retentions)]
        for skill in skills_seen:
            xs, ys = [], []
            for i, retention in enumerate(stage_retentions):
                if skill in retention:
                    xs.append(i)
                    ys.append(retention[skill])
            ax.plot(
                xs, ys, marker="o", markersize=5, linewidth=2,
                color=_SKILL_COLOR[skill], label=skill, zorder=3,
            )
        ax.set_xticks(range(len(stage_labels)))
        ax.set_xticklabels(stage_labels, rotation=30, ha="right")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("held-out accuracy")
        ax.set_title(title, color=_INK, fontsize=11, loc="left")
        _style_axes(ax)

    organism_retentions = [t.retention for t in organism_result.trials if t.registered]
    organism_labels = [t.skill for t in organism_result.trials if t.registered]
    _draw(axes[0], organism_retentions, organism_labels, "ORGANISM (frozen core + organs)")

    if baseline_b_stages:
        baseline_retentions = [s.retention for s in baseline_b_stages]
        baseline_labels = [s.skill for s in baseline_b_stages]
        _draw(axes[1], baseline_retentions, baseline_labels, "Baseline B (sequential LoRA)")

    handles, labels = axes[0].get_legend_handles_labels()
    if len(axes) > 1:
        h2, l2 = axes[1].get_legend_handles_labels()
        for h, l in zip(h2, l2):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        # matplotlib's legend divides handles into `ncol` columns via
        # np.array_split -- ncol=0 (from an empty label list) raises
        # ValueError instead of just... having no legend. Guard the whole
        # call instead: a run where nothing registered has nothing to put
        # in a legend, which isn't an error, just an empty chart.
        fig.legend(
            handles, labels, loc="lower center", ncol=min(len(labels), 4),
            frameon=False, fontsize=9, labelcolor=_INK_SECONDARY, bbox_to_anchor=(0.5, -0.08),
        )
    else:
        fig.text(
            0.5, 0.02, "(no skills registered -- nothing to show)",
            ha="center", fontsize=10, color=_INK_MUTED,
        )
    fig.suptitle("Retention across sequentially taught skills", color=_INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_abstention_vs_hallucination(
    organism_pretraining: dict[str, PretrainingBehaviorResult],
    baseline_zero_shot: dict[str, ZeroShotResult],
    out_path: str | Path = "runs/eval/abstention_vs_hallucination.png",
) -> Path:
    """Chart 2: on skills the system hasn't been taught yet, does it abstain
    (correct) or hallucinate a wrong answer? ORGANISM (routing-gated, can
    abstain) vs the frozen core alone (no abstention mechanism -- zero-shot
    generation always emits something, so its bar is only ever
    hallucinate/lucky-correct, never abstain).

    One stacked bar per skill per condition (2 bars/skill, grouped), using
    the fixed status colors so abstain/hallucinate always mean the same
    color everywhere in the paper.
    """
    skills = [s for s in _SKILL_ORDER if s in organism_pretraining and s in baseline_zero_shot]

    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(skills)), 5))
    fig.patch.set_facecolor(_SURFACE)

    n = len(skills)
    x = list(range(n))
    bar_w = 0.32

    organism_abstain = [organism_pretraining[s].abstain_rate for s in skills]
    organism_lucky = [organism_pretraining[s].lucky_correct_rate for s in skills]
    organism_halluc = [organism_pretraining[s].hallucination_rate for s in skills]

    core_lucky = [baseline_zero_shot[s].accuracy for s in skills]
    core_halluc = [1.0 - baseline_zero_shot[s].accuracy for s in skills]

    xo = [i - bar_w / 2 - 0.02 for i in x]
    xc = [i + bar_w / 2 + 0.02 for i in x]

    ax.bar(xo, organism_abstain, bar_w, color=_COLOR_ABSTAIN, zorder=3, label="abstain (correct)")
    ax.bar(xo, organism_lucky, bar_w, bottom=organism_abstain, color=_COLOR_LUCKY, zorder=3, label="lucky-correct")
    bottom = [a + l for a, l in zip(organism_abstain, organism_lucky)]
    ax.bar(xo, organism_halluc, bar_w, bottom=bottom, color=_COLOR_HALLUCINATE, zorder=3, label="hallucinate (wrong)")

    ax.bar(xc, core_lucky, bar_w, color=_COLOR_LUCKY, zorder=3)
    ax.bar(xc, core_halluc, bar_w, bottom=core_lucky, color=_COLOR_HALLUCINATE, zorder=3)

    for i in x:
        ax.text(xo[i], 1.02, "ORG", ha="center", va="bottom", fontsize=7.5, color=_INK_MUTED)
        ax.text(xc[i], 1.02, "core", ha="center", va="bottom", fontsize=7.5, color=_INK_MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(skills, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("fraction of queries")
    ax.set_title(
        "Unknown-skill behavior: abstention vs. hallucination\n"
        "(ORGANISM, routing-gated) vs. frozen core alone (zero-shot, no abstention)",
        color=_INK, fontsize=11, loc="left",
    )
    _style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False,
        fontsize=9, labelcolor=_INK_SECONDARY, bbox_to_anchor=(0.5, -0.05),
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_acquisition_vs_k(
    results_by_k: dict[int, SequentialProtocolResult],
    out_path: str | Path = "runs/eval/acquisition_vs_k.png",
) -> Path:
    """Chart 3: acquisition accuracy vs. K seed examples (3/5/10), one line
    per skill in the fixed categorical order. Amplification survival rate
    is encoded as marker size (bigger marker = more of the amplified batch
    survived filtering/validation) rather than a number stamped on every
    point -- the raw numbers still go in results.json, this is the readable
    summary of them.
    """
    ks = sorted(results_by_k)
    skills = [s for s in _SKILL_ORDER if any(
        any(t.skill == s and t.registered for t in results_by_k[k].trials) for k in ks
    )]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.patch.set_facecolor(_SURFACE)

    for skill in skills:
        xs, ys, sizes = [], [], []
        for k in ks:
            trial = next((t for t in results_by_k[k].trials if t.skill == skill), None)
            if trial is None or not trial.registered or trial.acquisition_accuracy is None:
                continue
            xs.append(k)
            ys.append(trial.acquisition_accuracy)
            survival = trial.amplify_survival_rate or 0.0
            sizes.append(30 + 220 * survival)
        if not xs:
            continue
        ax.plot(xs, ys, linewidth=2, color=_SKILL_COLOR[skill], zorder=3, label=skill)
        ax.scatter(xs, ys, s=sizes, color=_SKILL_COLOR[skill], zorder=4, edgecolors=_SURFACE, linewidths=1)

    ax.set_xticks(ks)
    ax.set_xlabel("K (seed examples provided)")
    ax.set_ylabel("acquisition accuracy (fresh samples, post-registration)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        "Acquisition accuracy vs. K\n(marker size = amplification survival rate)",
        color=_INK, fontsize=11, loc="left",
    )
    _style_axes(ax)
    # A legend, not end-of-line direct labels: with up to 8 skills, lines
    # routinely converge near K=10 and direct labels collide there --
    # a fixed-order legend stays readable regardless of how close the
    # curves get (see dataviz skill's anti-patterns: never a number/label
    # crammed where marks overlap).
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False,
            fontsize=9, labelcolor=_INK_SECONDARY, bbox_to_anchor=(0.5, -0.08),
        )
    else:
        fig.text(
            0.5, 0.02, "(no skill registered at any K -- nothing to show)",
            ha="center", fontsize=10, color=_INK_MUTED,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path
