import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import pickle # used to train and save the model

def train(df):
    df = df[["location","sqft","bhk_type","furnishing","price"]]

    # Encoding text values to numeric values
    df["location"] = df["location"].astype('category').cat.codes
    df["furnishing"] = df["furnishing"].astype('category').cat.codes
    df["bhk_type"] = df["bhk_type"].astype('category').cat.codes

    x = df[["location", "sqft", "bhk_type", "furnishing"]]
    y = df["price"]

    #Train the model
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor()
    }
    scores = {}
    for name,model in models.items():
        model.fit(X_train, y_train)
        scores[name] = model.score(X_test, y_test)
    best_model_name = max(scores, key=scores.get)
    best_model = models[best_model_name]
    """ LR - > 80
        DT - > 90
        RF - > 95"""
    with open("model.pkl","wb") as f:
        pickle.dump(best_model, f)

    return scores, best_model_name
