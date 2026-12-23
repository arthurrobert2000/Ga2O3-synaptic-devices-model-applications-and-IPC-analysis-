import itertools
import json
import numpy as np
import sklearn.metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

alphabet_size = 4                   # number of distinct 3x3 patterns A, B, ...
n_frames = 2                        # frames per sample
len_frame = 9                       # length of a frame in pixels (3x3)
read_values = np.arange(len_frame)  # which pixels of the last frame are read
n_samples = 4000                    # number of samples in a single experiment
noise = 0.01
n_experiments = 200

n_classes = alphabet_size ** n_frames
chance_last = 1 / alphabet_size

path = "data/"
with open(path) as f:
  p = json.load(f)
params = dict(k1=p["k_1"], e1=p["e_1"], c1=p["c_1"], k2=p["k_2"], e2=p["e_2"], c2=p["c_2"], baseline=p["baseline"])

classifier = "logistic"  # or classifier = "linear"

def make_dataset(rng, NOISE=noise):
    alphabet = rng.uniform(0, 1, (alphabet_size, len_frame))                           # generate an alphabet of random 3x3 patterns
    combos = np.array(list(itertools.product(range(alphabet_size), repeat=n_frames)))  # generate the pairs of frames making the different classes 
    labels = rng.integers(0, n_classes, size=n_samples)                                # generate a sequence of labels, used for the experiment
    idx = combos[labels]
    frames = np.clip(rng.normal(alphabet[idx], NOISE), 0, 1)                           # add noise to each frame 
    return frames, labels

if classifier == "linear" :

    def fit_predict_linear(X_tr, y_tr, X_te):
        scaler = StandardScaler().fit(X_tr)
        Y_tr = np.eye(n_classes)[y_tr]
        reg = LinearRegression().fit(scaler.transform(X_tr), Y_tr)
        return reg.predict(scaler.transform(X_te)).argmax(axis=1)

    def score(X, y):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=29)
        return sklearn.metrics.accuracy_score(y_te, fit_predict_linear(X_tr, y_tr, X_te))

elif classifier == "logistic" :

    C_LogReg=1e4    # inverse of regularisation strength

    def make_readout():
        return make_pipeline(StandardScaler(), LogisticRegression(C=C_LogReg, max_iter=10000))


    def score(X, y):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=29)
        clf = make_readout().fit(X_tr, y_tr)
        return sklearn.metrics.accuracy_score(y_te, clf.predict(X_te))


def device_features(frames, params, period):
    n = frames.shape[0]
    block = frames.reshape(n, n_frames * len_frame)
    out = simulate_photocurrent_endpoints_with_feedback(
        block.ravel(), **params, period=period, Lambda=Lambda)
    I = out["I_end"].reshape(n, n_frames * len_frame)
    last = I[:, (n_frames - 1) * len_frame: n_frames * len_frame]
    return last[:, read_values]


seeds = np.random.default_rng(17).integers(1, 10000, n_experiments)
datasets = [make_dataset(np.random.default_rng(int(s))) for s in seeds]

accuracies = np.empty((n_frequencies, n_experiments))

for i_exp, (frames, labels) in enumerate(datasets):
    X = device_features(frames, params, float(period))
    accuracies[i_exp] = score(X, labels)

print(f"Device accuracy is : {100 * np.mean(accuracies)} % +/- {100 * np.std(accuracies)}")
