"""Demo check: how good is pYIN pitch, and how much does it cost the classifier?          Owner: B

The demo (demo/hum_demo.py) feeds the model pitch extracted automatically by pYIN
(qbsh/audio.py), while every model is trained on the corpus's hand-labelled pitch.
This script measures that gap on corpus clips, where both are available:

    1. pitch agreement between pYIN and the labels (audio.pitch_agreement):
       voicing agreement, and pitch accuracy within 0.5 semitone
    2. the same trained softmax model scored on the labelled pitch vs on pYIN pitch

Output
    results/check_audio_{val,test}.csv  (pitch_source, top1, top5, top10, mrr,
                                         voicing_agreement, pitch_accuracy)

Run
    python -m experiments.check_audio [--final]       (needs librosa; ~1 min on the val year)
"""
from qbsh.audio import pitch_agreement, wavs_to_pitch
from qbsh.evaluation import save_results, score_report
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler
from qbsh.linear import SoftmaxRegression
from qbsh.pipeline import Pipeline

from .common import load_split, parse_args, results_name


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    print(f"extracting pYIN pitch from {len(target)} wavs ...")
    auto = wavs_to_pitch(target.wav_path)
    agreement = pitch_agreement(auto, target.pitch)
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in agreement.items()))

    # Same feature pipeline and softmax settings as the demo (histograms off until C's exist).
    model = Pipeline([KeyNormalizer("median"),
                      HandDesignedFeatures(use_pitch_hist=False, use_interval_hist=False),
                      StandardScaler()],
                     SoftmaxRegression(alpha=1.0, max_its=500)).fit(train.pitch, train.song_id)
    rows = []
    for source, pitch in (("labelled (.pv)", target.pitch), ("pYIN (audio.py)", auto)):
        row = {"pitch_source": source, **score_report(model.predict_scores(pitch), target.song_id),
               **agreement}
        print("  done  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in row.items()))
        rows.append(row)
    print(save_results(rows, results_name("check_audio", args.final)))


if __name__ == "__main__":
    main()
