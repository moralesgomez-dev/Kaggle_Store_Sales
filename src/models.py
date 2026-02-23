from xgboost import XGBRegressor
from features import make_pipeline


def get_models():
    """
    Get dictionary of available models.
    
    Returns:
        Dictionary with model name as key and pipeline as value
    """
    models = {
        "XGBoost": make_pipeline(
            XGBRegressor(
                n_estimators=1000,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        ),
        
        "XGBoost_Linear": make_pipeline(
            XGBRegressor(
                booster='gblinear',
                n_estimators=500,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        ),
        
        "XGBoost_Fast": make_pipeline(
            XGBRegressor(
                n_estimators=500,
                learning_rate=0.1,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        )
    }
    
    return models


def get_best_model():
    """
    Get the best performing model configuration.
    
    Returns:
        Pipeline with best model
    """
    return make_pipeline(
        XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    )