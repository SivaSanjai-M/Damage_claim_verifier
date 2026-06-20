"""Evaluate predicted output.csv against sample_claims.csv ground truth."""

import argparse

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate(predicted_path, ground_truth_path):
    pred = pd.read_csv(predicted_path)
    gt = pd.read_csv(ground_truth_path)

    merged = gt.merge(pred, on=["user_id", "image_paths"], suffixes=("_gt", "_pred"))

    results = {}

    status_acc = accuracy_score(
        merged["claim_status_gt"], merged["claim_status_pred"]
    )
    p, r, f, _ = precision_recall_fscore_support(
        merged["claim_status_gt"],
        merged["claim_status_pred"],
        labels=["supported", "contradicted", "not_enough_information"],
        zero_division=0,
    )
    results["claim_status_accuracy"] = status_acc
    results["claim_status_per_class"] = {
        "labels": ["supported", "contradicted", "not_enough_information"],
        "precision": p.tolist(),
        "recall": r.tolist(),
        "f1": f.tolist(),
    }

    ev_acc = accuracy_score(
        merged["evidence_standard_met_gt"].astype(str).str.lower(),
        merged["evidence_standard_met_pred"].astype(str).str.lower(),
    )
    results["evidence_accuracy"] = ev_acc

    issue_acc = accuracy_score(merged["issue_type_gt"], merged["issue_type_pred"])
    results["issue_type_accuracy"] = issue_acc

    def partial_match(gt_val, pred_val):
        gt_parts = set(str(gt_val).lower().split(";"))
        pred_parts = set(str(pred_val).lower().split(";"))
        return len(gt_parts & pred_parts) > 0

    part_matches = merged.apply(
        lambda row: partial_match(row["object_part_gt"], row["object_part_pred"]),
        axis=1,
    )
    results["object_part_partial_accuracy"] = part_matches.mean()

    severity_map = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": -1}
    gt_sev = merged["severity_gt"].map(severity_map)
    pred_sev = merged["severity_pred"].map(severity_map)
    valid_sev = (gt_sev != -1) & (pred_sev != -1)
    if valid_sev.sum() > 1:
        corr, _ = spearmanr(gt_sev[valid_sev], pred_sev[valid_sev])
        results["severity_spearman_correlation"] = corr

    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Claim Status Accuracy:        {results['claim_status_accuracy']:.3f}")
    print(f"Evidence Standard Accuracy:   {results['evidence_accuracy']:.3f}")
    print(f"Issue Type Accuracy:          {results['issue_type_accuracy']:.3f}")
    print(
        f"Object Part Partial Accuracy: {results['object_part_partial_accuracy']:.3f}"
    )
    if "severity_spearman_correlation" in results:
        print(
            f"Severity Spearman Correlation: {results['severity_spearman_correlation']:.3f}"
        )

    print("\nPer-Class Claim Status:")
    for i, label in enumerate(results["claim_status_per_class"]["labels"]):
        prec = results["claim_status_per_class"]["precision"][i]
        rec = results["claim_status_per_class"]["recall"][i]
        f1 = results["claim_status_per_class"]["f1"][i]
        print(f"  {label:30s}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")

    print("\nConfusion Matrix (claim_status):")
    cm = confusion_matrix(
        merged["claim_status_gt"],
        merged["claim_status_pred"],
        labels=["supported", "contradicted", "not_enough_information"],
    )
    print(
        pd.DataFrame(
            cm,
            index=["supported", "contradicted", "NEI"],
            columns=["supported", "contradicted", "NEI"],
        )
    )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted", required=True)
    parser.add_argument("--ground_truth", required=True)
    args = parser.parse_args()
    evaluate(args.predicted, args.ground_truth)
