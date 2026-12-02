# San Diego Airbnb Price Predictor (Group 12B, BANA 212)
# Trains the final gradient boosting model at startup (~30 s) from the cleaned, feature-engineered
# data in model_data.csv, then serves the Gradio demo from Step 10.
import numpy as np, pandas as pd, gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# --- Data and features (see decision log: cleaning C1-C6, features F1-F9) ---
data = pd.read_csv("model_data.csv")
categorical_features = ["neighbourhood_cleansed", "room_type", "property_group"]
beach_features = ["dist_beach_mi", "is_beachfront", "is_waterfront"]
numeric_features = [c for c in data.columns if c not in categorical_features + beach_features + ["log_price"]]
all_features = numeric_features + beach_features + categorical_features

X, y = data[all_features], data["log_price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)   # M1

pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features + beach_features),
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), categorical_features),
], sparse_threshold=0)
final_model = Pipeline([("pre", pre), ("model", HistGradientBoostingRegressor(
    learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=10, l2_regularization=0.0, random_state=42))])
final_model.fit(X_train, y_train)
test_mae = mean_absolute_error(np.exp(y_test), np.exp(final_model.predict(X_test)))
print(f"Model trained. Test MAE: ${test_mae:.1f}")

# --- A "typical listing" template: median numbers, most common categories (from training data) ---
template = {c: X_train[c].median() for c in numeric_features + beach_features}
template.update({c: X_train[c].mode()[0] for c in categorical_features})

neighborhoods = sorted(X_train["neighbourhood_cleansed"].unique())
room_types = ["Entire home/apt", "Private room", "Shared room"]
property_types = sorted(X_train["property_group"].unique())
nb_beach_dist = X_train.groupby("neighbourhood_cleansed")["dist_beach_mi"].median().round(1)

def make_listing(neighborhood, room_type, property_type, guests, bedrooms, bathrooms,
                 dist_beach, beachfront, pool, hot_tub, parking, ac):
    row = dict(template)
    row.update({"neighbourhood_cleansed": neighborhood, "room_type": room_type, "property_group": property_type,
                "accommodates": guests, "bedrooms": bedrooms, "bathrooms": bathrooms, "beds": max(1, bedrooms),
                "dist_beach_mi": dist_beach, "is_beachfront": int(beachfront), "has_pool": int(pool),
                "has_hot_tub": int(hot_tub), "has_free_parking": int(parking), "has_ac": int(ac)})
    return pd.DataFrame([row])[all_features]

def predict_price(*inputs):
    listing = make_listing(*inputs)
    price = float(np.exp(final_model.predict(listing))[0])

    distances = np.arange(0, 10.25, 0.25)
    whatif = pd.concat([listing.assign(dist_beach_mi=d) for d in distances])
    curve = np.exp(final_model.predict(whatif))

    current = inputs[6]
    closer_d = max(0.0, current - 1)
    closer = float(np.exp(final_model.predict(listing.assign(dist_beach_mi=closer_d)))[0])

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(distances, curve, color="#e07b39", lw=2.5)
    ax.scatter([current], [price], color="black", zorder=3, s=60, label="This listing")
    ax.set(xlabel="Distance to nearest beach (miles)", ylabel="Predicted nightly price ($)",
           title="How this listing's price changes with beach distance")
    ax.legend(); plt.tight_layout()

    low, high = price * 0.8, price * 1.2   # typical error is ~20%
    summary = (f"## Predicted nightly price: **${price:,.0f}**\n"
               f"Typical range: ${low:,.0f} – ${high:,.0f}\n\n"
               f"🏖️ **At {closer_d:.1f} mi from the beach** (now {current:.1f} mi): "
               f"${closer:,.0f} ({(closer / price - 1) * 100:+.1f}%)")
    plt.close(fig)
    return summary, fig

with gr.Blocks(title="San Diego Airbnb Price Predictor") as demo:
    gr.Markdown("# 🏠 San Diego Airbnb Price Predictor\n"
                f"Gradient boosting model trained on {len(X_train):,} San Diego listings (Aug 2019). "
                f"Test-set accuracy: typical error ≈ ${test_mae:,.0f} per night.")
    with gr.Row():
        with gr.Column():
            neighborhood = gr.Dropdown(neighborhoods, value="Pacific Beach", label="Neighborhood")
            room_type = gr.Radio(room_types, value="Entire home/apt", label="Room type")
            property_type = gr.Dropdown(property_types, value="House", label="Property type")
            guests = gr.Slider(1, 16, value=4, step=1, label="Guests")
            bedrooms = gr.Slider(0, 8, value=2, step=1, label="Bedrooms (0 = studio)")
            bathrooms = gr.Slider(0.5, 6, value=1, step=0.5, label="Bathrooms")
            dist_beach = gr.Slider(0, 10, value=float(nb_beach_dist["Pacific Beach"]), step=0.1,
                                   label="Distance to nearest beach (miles), auto-set from neighborhood, adjustable")
            with gr.Row():
                beachfront = gr.Checkbox(label="Beachfront")
                pool = gr.Checkbox(label="Pool")
                hot_tub = gr.Checkbox(label="Hot tub")
            with gr.Row():
                parking = gr.Checkbox(value=True, label="Free parking")
                ac = gr.Checkbox(label="Air conditioning")
            button = gr.Button("Predict price", variant="primary")
        with gr.Column():
            result = gr.Markdown()
            chart = gr.Plot()

    inputs = [neighborhood, room_type, property_type, guests, bedrooms, bathrooms,
              dist_beach, beachfront, pool, hot_tub, parking, ac]
    neighborhood.change(lambda nb: float(nb_beach_dist[nb]), neighborhood, dist_beach)
    button.click(predict_price, inputs, [result, chart])
    demo.load(predict_price, inputs, [result, chart])   # show a prediction as soon as the page opens

demo.launch()
