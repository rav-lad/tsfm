"""Multi-resolution forecast with a single shared checkpoint."""
import numpy as np


def multiresolution_predictor(predict, factor=4):
    def forecast(contexts, prediction_length, seasonality):
        point, quant = predict(contexts, prediction_length, seasonality)
        eligible = [i for i, x in enumerate(contexts) if len(x) >= 64 * factor]
        if not eligible or prediction_length < 2 * factor:
            return point, quant
        coarse = []
        for i in eligible:
            x = np.asarray(contexts[i])
            blocks = x[-(len(x) // factor * factor):].reshape(-1, factor)
            valid = np.isfinite(blocks)
            count = valid.sum(axis=1)
            coarse.append(np.divide(np.where(valid, blocks, 0).sum(axis=1), count,
                                    out=np.full(len(blocks), np.nan), where=count > 0))
        coarse_len = (prediction_length + factor - 1) // factor
        low, _ = predict(coarse, coarse_len, seasonality)
        # Correct the block level while preserving the fine-scale forecast shape.
        for row, i in enumerate(eligible):
            means = np.add.reduceat(point[i], np.arange(0, prediction_length, factor))
            means /= np.minimum(factor, prediction_length - np.arange(0, prediction_length, factor))
            shift = .25 * np.repeat(low[row] - means, factor)[:prediction_length]
            point[i] += shift
            if quant is not None:
                quant[i] += shift[:, None]
        return point, quant
    return forecast
