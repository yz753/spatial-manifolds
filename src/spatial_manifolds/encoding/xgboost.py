"""Original Eddie Poisson encoding model, history filters and CV.

Uses xgb.train with 200 rounds. The historical n_estimators parameter is retained
for equivalence, but xgb.train does not use it to set the number of rounds.
History is built before splitting contiguous folds, exactly as in the source.
"""

import warnings
import numpy as np
from sklearn.model_selection import KFold
import xgboost as xgb


class MLencoding(object):
    def __init__(
        self,
        tunemodel="xgboost",
        spike_history=False,
        cov_history=False,
        random_state=1,
        window=0,
        n_filters=0,
        max_time=0,
        n_every=1,
        verbose=0,
        is_ensemble=False,
        first_order_models=None,
    ):
        """
        Initialize the object
        """
        if is_ensemble:
            raise ValueError("Eddie assays use single XGBoost models, not ensembles.")
        self.tunemodel = tunemodel
        self.verbose = verbose
        self.spike_history = spike_history
        self.cov_history = cov_history
        self.window = window
        self.n_filters = n_filters
        self.max_time = max_time
        self.n_every = n_every
        self.is_ensemble = is_ensemble
        self.first_order_models = first_order_models
        np.random.seed(random_state)
        valid_models = ["xgboost"]
        if tunemodel not in valid_models:
            raise NotImplementedError("Invalid model type. Got {}, not in {}".format(tunemodel, valid_models))
        self.set_default_params()
        if spike_history or cov_history:
            try:
                assert all([p > 0 for p in [window, n_filters, max_time]])
                assert isinstance(n_filters, int)
            except AssertionError:
                print(
                    "window,n_filters, and max_time must all be "
                    + " greater than 0 if spike or covariate history are used."
                )
                raise
            try:
                assert int(max_time / window) >= n_filters
            except AssertionError:
                print(
                    "There are more time filters than there are time points "
                    + "per example. Need max_time//window >= n_filters"
                )
                raise

    def set_default_params(self):
        """
        A function that sets model parameters to some default.

        """
        tunemodel = self.tunemodel
        self.params = {
            "objective": "count:poisson",
            "eval_metric": "logloss",
            "seed": 2925,
            "silent": 1,
            "learning_rate": 0.05,
            "min_child_weight": 2,
            "n_estimators": 580,
            "subsample": 0.6,
            "max_depth": 5,
            "gamma": 0.4,
        }
        self.default_params = True

    def set_params(self, params):
        """Method for setting the parameters of the regression method."""
        assert isinstance(params, dict)
        for k in params.keys():
            self.params[k] = params[k]
        self.default_params = False

    def get_params(self):
        """Prints the current parameters of the model."""
        return self.params

    def fit(self, X, Y, get_history_terms=True):
        """
        Fits the model to the data in X to predict the response Y.

        Imports models and creates model instance as well.

        Parameters
        ----------
        X: float, n_samples x n_features, features of interest
        Y: float, n_samples x 1, population activity
        get_history_terms = Boolean. Whether to compute the temporal features.
                    Note that if spike_history and cov_history are False,
                    no history will be computed anyways and the flag does nothing.


        """
        if self.default_params:
            warnings.warn(
                "\n  Using default hyperparameters. Consider optimizing on"
                + " a held-out dataset using, e.g. hyperopt or random search"
            )
        if get_history_terms:
            X, Y = self.get_all_with_history(X, Y)
        dtrain = xgb.DMatrix(X, label=Y)
        num_round = 200
        self.model = xgb.train(self.params, dtrain, num_round)

    def predict(self, X, get_history_terms=True):
        """
        Compute the firing rates for the neuron
        based on the fit of specified tuning model.


        Parameters
        ----------
        X: float, n_samples x n_features, feature of interest
        get_history_terms = Boolean. Whether to compute the temporal features.
                    Note that if spike_history and cov_history are False,
                    no history will be computed anyways and the flag does nothing.

        Outputs
        -------
        Y: float, (n_samples,) , predicted activity
        """
        Y_null = np.zeros((X.shape[0],))
        if get_history_terms:
            X, Y_null = self.get_all_with_history(X, Y_null)
        X = xgb.DMatrix(X)
        Y = self.model.predict(X)
        return Y.flatten()

    def raised_cosine_filter(self, n_bins, k, nBases=15):
        """Return a cosine bump, kth of nBases, such that the bases tile
        the interval [0, n_bins].

        To plot these bases:
        for i in range(10):
            b =  raised_cosine_filter(250, i, nBases = 10)
            plt.plot(b)
        """
        assert all([isinstance(p, int) for p in [n_bins, k, nBases]])
        t = np.linspace(0, self.max_time, n_bins)
        nt = np.log(t + 0.1)
        cSt, cEnd = (nt[1], nt[-1])
        db = (cEnd - cSt) / nBases
        c = np.arange(cSt, cEnd, db)
        bas = np.zeros((nBases, t.shape[0]))
        filt = lambda x: (np.cos(np.maximum(-np.pi, np.minimum(np.pi, (nt - c[x]) * np.pi / db))) + 1) / 2
        this_filt = filt(k)
        return this_filt / np.sum(this_filt)

    def temporal_filter(self, variables, nfilt=10, keras_format=False, scale=None):
        """Performs convolution of various filters upon each variable (column) in the input array
        Inputs:
        variables = an array of shape (n_bins, n_variables)
        nfilt = number of filters
        keras_format = return a 2d or 3d array
        scale = function for scaling, centering variables.

        Outputs:
        history_filters = an array of shape(n_bins, n_variables x n_filters)
                                            OR
                          an array of shape(n_bins, n_filters, n_variables) if keras_format
        ^ these are different shapes because of the redundant 3D
        format that Keras wants its variables for RNNs
        """
        if scale == None:
            scale = lambda x: x
        if variables.ndim == 1:
            variables = np.reshape(variables, (variables.shape[0], 1))
        window = self.window
        n_bins = int(self.max_time / window)
        n_vars = variables.shape[1]
        history_filters = np.zeros((variables.shape[0], n_vars * nfilt))
        if keras_format:
            history_filters = np.zeros((variables.shape[0], nfilt, n_vars))
        for i in range(nfilt):
            filt = self.raised_cosine_filter(n_bins, i, nfilt)
            this_filter = np.zeros(variables.shape)
            for j in range(n_vars):
                temp = np.convolve(variables[:, j], filt)[: variables.shape[0]]
                this_filter[:, j] = temp
            if keras_format:
                history_filters[:, i, :] = scale(this_filter)
            else:
                history_filters[:, n_vars * i : n_vars * (i + 1)] = this_filter
        return history_filters

    def get_all_with_history(
        self,
        raw_covariates,
        raw_spikes,
        cov_history=None,
        nfilt=None,
        spike_history=None,
        normalize=False,
        n_every=None,
    ):
        """

        Inputs:
        raw_spikes = (nbins,) array of binned spikes
        raw_covariates = (nbins,nvars) array of binned covariates
        cov_history = whether to use covariate history in prediction
        spike_history = whether to use spike history in predicition
        normalize = whether to set normalize mean and covariance of all covariates & their history
        n_every = predict all time bins (nevery = 1), or every once in a while?
                    Note that if time bins are randomly selected for test/train split,
                    use nevery >= 250/time_window to prevent leakage
        nfilt = number of temporal features. Uses raised cosine bases up to 250 ms



        Returns:
        covariates = array with columns as covariates. Columns go:
                [current cov.] + [cov. convolved with temporal filters, if chosen] +
                [spike history convolated with filters]
        spikes = an array of spike bins, to be used as training/test Y

        """
        if cov_history == None:
            cov_history = self.cov_history
        if nfilt == None:
            nfilt = self.n_filters
        if spike_history == None:
            spike_history = self.spike_history
        if n_every == None:
            n_every = self.n_every
        assert raw_spikes.ndim == 1
        data_indices = range(n_every - 1, raw_spikes.shape[0], n_every)
        spikes = raw_spikes[data_indices]
        covariates = raw_covariates[data_indices, :]
        if spike_history:
            spike_histories = self.temporal_filter(raw_spikes, nfilt)
            assert spike_histories.shape == (raw_spikes.shape[0], nfilt)
            covariates = np.hstack((covariates, spike_histories[data_indices, :]))
        if cov_history:
            cov_histories = self.temporal_filter(raw_covariates, nfilt)
            assert cov_histories.shape == (raw_spikes.shape[0], nfilt * raw_covariates.shape[1])
            covariates = np.hstack((covariates, cov_histories[data_indices, :]))
        if normalize:
            from sklearn.preprocessing import scale

            covariates = scale(covariates)
        return (covariates, spikes)

    def fit_cv(self, X, Y, n_cv=10, verbose=1, continuous_folds=False):
        """Performs cross-validated fitting.

        Input
        =====
        X  = input data
        Y = spiking data
        n_cv = number of cross-validations folds
        continuous_folds = True/False. whether to split folds randomly or to
                        split them in contiguous chunks. The latter is advantageous
                        when using spike history as a covariate to prevent
                        leakage across folds

        Returns
        (Y_hat, pR2_cv); a vector of predictions Y_hat with the
        same dimensions as Y, and a list of pR2 scores on each fold pR2_cv.





        """
        if not continuous_folds:
            if self.spike_history:
                try:
                    assert self.n_every >= int(self.max_time / self.window)
                except AssertionError:
                    print(
                        "Warning: Using random CV folds when spike history is used "
                        + "will cause data leakage unless we predict spikes at an "
                        + "interval greater than the length of history used to predict.\n"
                        + "Set continuous_folds = True "
                        + "or increase n_every above max_time/window"
                    )
        if np.ndim(X) == 1:
            X = np.transpose(np.atleast_2d(X))
        n_samples = X.shape[0]
        X, Y = self.get_all_with_history(X, Y)
        Y_hat = np.zeros(len(Y))
        pR2_cv = list()
        if continuous_folds:
            assert self.n_every == 1
            for i in range(n_cv):
                if verbose > 1:
                    print("...runnning cv-fold", i, "of", n_cv)
                test_start = int(n_samples * i / n_cv)
                test_end = int(n_samples * (i + 1) / n_cv)
                train_indices = list(range(n_samples)[:test_start]) + list(range(n_samples)[test_end:])
                Xr = X[train_indices, :]
                Yr = Y[train_indices]
                Xt = X[test_start:test_end, :]
                Yt = Y[test_start:test_end]
                self.fit(Xr, Yr, get_history_terms=False)
                Yt_hat = self.predict(Xt, get_history_terms=False)
                Yt_hat = np.squeeze(Yt_hat)
                Y_hat[test_start:test_end] = Yt_hat
                pR2 = self.poisson_pseudoR2(Yt, Yt_hat, np.mean(Yr))
                pR2_cv.append(pR2)
                if verbose > 1:
                    print("pR2: ", pR2)
        else:
            cv_kf = KFold(n_splits=n_cv, shuffle=True, random_state=42)
            skf = cv_kf.split(X)
            i = 1
            for idx_r, idx_t in skf:
                if verbose > 1:
                    print("...runnning cv-fold", i, "of", n_cv)
                i += 1
                Xr = X[idx_r, :]
                Yr = Y[idx_r]
                Xt = X[idx_t, :]
                Yt = Y[idx_t]
                self.fit(Xr, Yr, get_history_terms=False)
                Yt_hat = self.predict(Xt, get_history_terms=False)
                Y_hat[idx_t] = Yt_hat
                pR2 = self.poisson_pseudoR2(Yt, Yt_hat, np.mean(Yr))
                pR2_cv.append(pR2)
                if verbose > 1:
                    print("pR2: ", pR2)
        if verbose > 0:
            print("pR2_cv: %0.6f (+/- %0.6f)" % (np.mean(pR2_cv), np.std(pR2_cv) / np.sqrt(n_cv)))
        return (Y_hat, pR2_cv)

    def poisson_pseudoR2(self, y, yhat, ynull):
        yhat = yhat.reshape(y.shape)
        eps = np.spacing(1)
        L1 = np.sum(y * np.log(eps + yhat) - yhat)
        L1_v = y * np.log(eps + yhat) - yhat
        L0 = np.sum(y * np.log(eps + ynull) - ynull)
        LS = np.sum(y * np.log(eps + y) - y)
        R2 = 1 - (LS - L1) / (LS - L0)
        return R2
