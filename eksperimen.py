import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

CLASSES = ["Effective", "Moderately Effective", "Ineffective"]


def evaluasi_loocv(X, y, model_factory):
    loo = LeaveOneOut()
    y_true, y_pred, y_proba = [], [], []

    for train_idx, test_idx in loo.split(X):
        clf = model_factory()
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])

        y_true.append(y.iloc[test_idx].values[0])
        y_pred.append(clf.predict(X.iloc[test_idx])[0])

        probs = np.zeros(len(CLASSES))
        pred_p = clf.predict_proba(X.iloc[test_idx])[0]
        for idx_c, c_name in enumerate(clf.classes_):
            probs[CLASSES.index(c_name)] = pred_p[idx_c]
        y_proba.append(probs)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_proba = np.array(y_proba)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "benar": int((y_true == y_pred).sum()),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(
            precision_score(y_true, y_pred, average="macro", zero_division=0), 4
        ),
        "recall_macro": round(
            recall_score(y_true, y_pred, average="macro", zero_division=0), 4
        ),
        "f1_macro": round(
            f1_score(y_true, y_pred, average="macro", zero_division=0), 4
        ),
        "roc_auc_ovr": round(
            roc_auc_score(
                label_binarize(y_true, classes=CLASSES),
                y_proba,
                multi_class="ovr",
                average="macro",
            ),
            4,
        ),
        "cm": confusion_matrix(y_true, y_pred, labels=CLASSES),
        "report": classification_report(
            y_true, y_pred, labels=CLASSES, zero_division=0
        ),
    }


def uji_permutasi_loocv(X, y, criterion="entropy", max_depth=3, n_perm=1000, seed=42):
    y_arr = y.values
    obs = evaluasi_loocv(
        X, y, lambda: DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=seed)
    )
    rng = np.random.RandomState(seed)
    perm_accs, perm_f1s = [], []

    for _ in range(n_perm):
        y_perm = pd.Series(rng.permutation(y_arr))
        res_p = evaluasi_loocv(
            X, y_perm, lambda: DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=seed)
        )
        perm_accs.append(res_p["accuracy"])
        perm_f1s.append(res_p["f1_macro"])

    perm_accs = np.array(perm_accs)
    perm_f1s = np.array(perm_f1s)
    p_acc = (np.sum(perm_accs >= obs["accuracy"]) + 1) / (n_perm + 1)
    p_f1 = (np.sum(perm_f1s >= obs["f1_macro"]) + 1) / (n_perm + 1)

    return {
        "obs_acc": obs["accuracy"],
        "mean_perm_acc": round(float(perm_accs.mean()), 4),
        "p_acc": round(float(p_acc), 4),
        "obs_f1": obs["f1_macro"],
        "mean_perm_f1": round(float(perm_f1s.mean()), 4),
        "p_f1": round(float(p_f1), 4),
    }


def simpan_pohon(clf, feature_names, judul, nama_file):
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=clf.classes_.tolist(),
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(judul, fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(nama_file, dpi=200)
    plt.close()


def simpan_confusion_matrix(cm, judul, nama_file):
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(judul, fontsize=11.5, fontweight="bold", pad=12)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(nama_file, dpi=200)
    plt.close()


def simpan_feature_importance(clf, feature_names, judul, nama_file):
    imp = pd.Series(clf.feature_importances_, index=feature_names)
    imp = imp[imp > 0].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    imp.plot(kind="barh", color="#1F4E78", ax=ax)
    ax.set_title(judul, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Nilai Importance (Information Gain)")
    for idx, val in enumerate(imp.values):
        ax.text(val + 0.012, idx, f"{val:.3f}", va="center")
    ax.set_xlim(0, max(imp.values) + 0.14)
    plt.tight_layout()
    plt.savefig(nama_file, dpi=200)
    plt.close()


def main():
    print("=== VERSI LINGKUNGAN IMPLEMENTASI ===")
    print(
        f"Python {sys.version.split()[0]} | pandas {pd.__version__} | "
        f"numpy {np.__version__} | scikit-learn {sklearn.__version__} | "
        f"scipy {scipy.__version__} | matplotlib {matplotlib.__version__}\n"
    )

    input_file = "Data_PMP_PMBOK5.csv"
    df = pd.read_csv(input_file, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(input_file, sep=",")

    y = df["Label_Efektivitas"]

    # Feature Engineering: 5 artefak biner (utama) & 3 artefak biner inti S2 (ablasi)
    df["PMBOK5_Jml_Artefak_Kunci"] = (
        df["T2_Plan_Scope_Ada_RTM"]
        + df["T2_Plan_CostHR_Ada_RACI"]
        + df["T2_Plan_Risk_Ada_Kuantitatif"]
        + df["T2_Plan_Proc_Ada_MakeOrBuy"]
        + df["T4_Mon_Cost_Ada_EVM"]
    )
    df["PMBOK5_Jml_Artefak_Inti3"] = (
        df["T2_Plan_Scope_Ada_RTM"]
        + df["T2_Plan_CostHR_Ada_RACI"]
        + df["T4_Mon_Cost_Ada_EVM"]
    )

    drop_cols = [
        "Kode_Proyek",
        "Nama_Proyek",
        "Skor_Efektivitas",
        "Label_Efektivitas",
        "PMBOK5_Jml_Artefak_Kunci",
        "PMBOK5_Jml_Artefak_Inti3",
    ]
    fitur_s1 = [c for c in df.columns if c not in drop_cols]
    fitur_s2 = [
        "T2_Plan_Scope_Ada_RTM",
        "T2_Plan_Time_Beban_Minggu",
        "T2_Plan_CostHR_Persen_SDM",
        "T2_Plan_CostHR_Persen_Reserve",
        "T2_Plan_CostHR_Ada_RACI",
        "T4_Mon_Jml_Laporan",
        "T4_Mon_Anggota_CCB",
        "T4_Mon_Cost_Ada_EVM",
        "T4_Mon_Qual_Jml_Testing",
        "T5_Close_Kriteria_Tutup",
    ]
    fitur_num7 = [
        "T2_Plan_Time_Beban_Minggu",
        "T2_Plan_CostHR_Persen_SDM",
        "T2_Plan_CostHR_Persen_Reserve",
        "T4_Mon_Jml_Laporan",
        "T4_Mon_Anggota_CCB",
        "T4_Mon_Qual_Jml_Testing",
        "T5_Close_Kriteria_Tutup",
    ]
    fitur_num6 = [c for c in fitur_num7 if c != "T2_Plan_Time_Beban_Minggu"]
    fitur_s3a = ["PMBOK5_Jml_Artefak_Inti3"] + fitur_num7
    fitur_s3b = ["PMBOK5_Jml_Artefak_Kunci"] + fitur_num7
    fitur_s3c = ["PMBOK5_Jml_Artefak_Kunci"] + [
        c for c in fitur_s1
        if c not in [
            "T2_Plan_Scope_Ada_RTM",
            "T2_Plan_CostHR_Ada_RACI",
            "T2_Plan_Risk_Ada_Kuantitatif",
            "T2_Plan_Proc_Ada_MakeOrBuy",
            "T4_Mon_Cost_Ada_EVM",
        ]
    ]

    daftar_uji = [
        ("Baseline_ZeroRule_MostFreq", fitur_s1, "most_frequent", lambda: DummyClassifier(strategy="most_frequent")),
        ("Baseline_Random_Uniform", fitur_s1, "uniform", lambda: DummyClassifier(strategy="uniform", random_state=42)),
        ("S1_Semua_16_Fitur", fitur_s1, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("S1_Semua_16_Fitur", fitur_s1, "gini", lambda: DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)),
        ("S2_Inti_PMBOK_10", fitur_s2, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("S2_Inti_PMBOK_10", fitur_s2, "gini", lambda: DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)),
        ("S3a_Ablasi_3Artefak_8", fitur_s3a, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("S3a_Ablasi_3Artefak_8", fitur_s3a, "gini", lambda: DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)),
        ("S3b_Utama_5Artefak_8", fitur_s3b, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("S3b_Utama_5Artefak_8", fitur_s3b, "gini", lambda: DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)),
        ("S3c_Ablasi_5Artefak_12", fitur_s3c, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("Sens1_Tanpa_Artefak_7", fitur_num7, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
        ("Sens2_Hanya_6ZeroImp", fitur_num6, "entropy", lambda: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)),
    ]

    rows, detail = [], {}
    for nama, cols, crit, fn in daftar_uji:
        res = evaluasi_loocv(df[cols], y, fn)
        rows.append(
            {
                "Skenario": nama,
                "Jml_Fitur": len(cols),
                "Kriteria": crit,
                "Benar": f"{res['benar']}/8",
                "Akurasi_LOOCV": res["accuracy"],
                "Precision_Macro": res["precision_macro"],
                "Recall_Macro": res["recall_macro"],
                "F1_Macro": res["f1_macro"],
                "ROC_AUC_OvR": res["roc_auc_ovr"],
            }
        )
        detail[(nama, crit)] = res

    df_ringkasan = pd.DataFrame(rows)
    df_ringkasan.to_csv("hasil_perbandingan_pmbok5_lengkap.csv", index=False, sep=";", encoding="utf-8-sig")
    print("=== RINGKASAN PERBANDINGAN EKSPERIMEN & ABLASI (LOOCV) ===")
    print(df_ringkasan.to_string(index=False))

    # Interval Kepercayaan 95% untuk Akurasi Terbaik (7/8)
    ci_wilson = stats.binomtest(7, 8).proportion_ci(confidence_level=0.95, method="wilson")
    ci_exact = stats.binomtest(7, 8).proportion_ci(confidence_level=0.95, method="exact")
    print(
        f"\n=== INTERVAL KEPERCAYAAN 95% AKURASI S3 (7/8 = 87.5%) ===\n"
        f"Wilson Score 95% CI      : [{ci_wilson.low*100:.1f}%, {ci_wilson.high*100:.1f}%]\n"
        f"Exact Clopper-Pearson CI : [{ci_exact.low*100:.1f}%, {ci_exact.high*100:.1f}%]"
    )

    # Uji Permutasi (1000 iterasi)
    print("\n=== UJI PERMUTASI STATISTIK (1.000 ITERASI) ===")
    for label, cols in [("S3a_Ablasi_3Artefak_8", fitur_s3a), ("S3b_Utama_5Artefak_8", fitur_s3b)]:
        p_res = uji_permutasi_loocv(df[cols], y, criterion="entropy", max_depth=3, n_perm=1000, seed=42)
        print(
            f"{label}: Acc={p_res['obs_acc']*100:.1f}% (Null={p_res['mean_perm_acc']*100:.2f}%, p={p_res['p_acc']:.4f}) | "
            f"F1={p_res['obs_f1']*100:.1f}% (Null={p_res['mean_perm_f1']*100:.2f}%, p={p_res['p_f1']:.4f})"
        )

    # Uji Stabilitas 50 Random Seeds
    print("\n=== UJI STABILITAS 50 RANDOM SEEDS (0..49) ===")
    for label, cols in [("S3a_Ablasi_3Artefak_8", fitur_s3a), ("S3b_Utama_5Artefak_8", fitur_s3b)]:
        accs = [
            evaluasi_loocv(
                df[cols], y, lambda s=s: DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=s)
            )["accuracy"]
            for s in range(50)
        ]
        print(f"{label}: Mean={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% (Min={np.min(accs)*100:.1f}%, Max={np.max(accs)*100:.1f}%)")

    # Korelasi Spearman terhadap Skor_Efektivitas & Komposit Artefak
    print("\n=== KORELASI SPEARMAN FITUR TERHADAP SKOR & KOMPOSIT ARTEFAK ===")
    corr_rows = []
    for c in fitur_s1 + ["PMBOK5_Jml_Artefak_Inti3", "PMBOK5_Jml_Artefak_Kunci"]:
        r_s, p_s = stats.spearmanr(df[c], df["Skor_Efektivitas"])
        r_a, _ = stats.spearmanr(df[c], df["PMBOK5_Jml_Artefak_Kunci"])
        corr_rows.append({"Fitur": c, "rho_Skor": round(r_s, 3), "p_Skor": round(p_s, 4), "rho_Artefak5": round(r_a, 3)})
    df_corr = pd.DataFrame(corr_rows).sort_values("rho_Skor", key=abs, ascending=False)
    print(df_corr.to_string(index=False))

    # Simpan ulang gambar utama
    clf_s2 = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42).fit(df[fitur_s2], y)
    clf_s3 = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42).fit(df[fitur_s3b], y)
    res_best = detail[("S3b_Utama_5Artefak_8", "entropy")]

    simpan_pohon(clf_s2, fitur_s2, "Pohon Keputusan Skenario 2 (10 Fitur Inti PMBOK Ed. 5)", "pohon_keputusan_pmbok5_s2.png")
    simpan_pohon(clf_s3, fitur_s3b, "Pohon Keputusan Skenario 3b (Model Terbaik LOOCV 87.5% - PMBOK Ed. 5)", "pohon_keputusan_pmbok5_s3.png")
    simpan_confusion_matrix(res_best["cm"], "Confusion Matrix LOOCV - Skenario 3b (PMBOK Ed. 5)", "confusion_matrix_pmbok5_s3.png")
    simpan_feature_importance(clf_s2, fitur_s2, "Feature Importance - Skenario 2 (10 Fitur Inti PMBOK Ed. 5)", "feature_importance_pmbok5_s2.png")
    simpan_feature_importance(clf_s3, fitur_s3b, "Feature Importance - Skenario 3b (Model Terbaik PMBOK Ed. 5)", "feature_importance_pmbok5_s3.png")


if __name__ == "__main__":
    main()