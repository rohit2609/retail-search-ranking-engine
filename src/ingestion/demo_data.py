from __future__ import annotations

import random

import pandas as pd


def create_demo_catalog(rows: int = 250, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic retail catalog used only when ./data is empty."""
    rng = random.Random(seed)
    categories = {
        "Electronics": ["wireless earbuds", "smart watch", "4k monitor", "usb c charger"],
        "Grocery": ["organic coffee", "almond milk", "olive oil", "protein bar"],
        "Beauty": ["vitamin c serum", "sunscreen spf 50", "hydrating shampoo", "lip balm"],
        "Home": ["air fryer", "cotton towel", "desk lamp", "storage basket"],
        "Sports": ["running shoes", "yoga mat", "water bottle", "fitness tracker"],
    }
    brands = ["Aster", "Nexa", "Carrefour", "BluePeak", "FreshCo", "UrbanFit", "Luma"]
    rows_out = []
    for idx in range(rows):
        category = rng.choice(list(categories))
        base = rng.choice(categories[category])
        brand = rng.choice(brands)
        size = rng.choice(["", " mini", " pro", " family pack", " 2 pack"])
        title = f"{brand} {base}{size}".strip().title()
        price = round(rng.uniform(2.5, 299.0), 2)
        rating = round(rng.uniform(3.1, 5.0), 1)
        reviews = rng.randint(0, 5000)
        inventory = rng.randint(0, 2000)
        popularity = int((rating * 20) + reviews * 0.05 + rng.randint(0, 250))
        rows_out.append(
            {
                "product_id": f"SKU-{idx + 1:05d}",
                "title": title,
                "description": (
                    f"{title} for everyday retail shoppers. Includes durable materials, "
                    f"clear product information, fast delivery eligibility, and {category.lower()} use cases."
                ),
                "brand": brand,
                "category": category,
                "price": price,
                "rating": rating,
                "review_count": reviews,
                "inventory": inventory,
                "popularity": popularity,
                "search_keywords": f"{base}, {brand}, {category}",
                "clicks": rng.randint(0, 500),
                "purchases": rng.randint(0, 80),
            }
        )
    return pd.DataFrame(rows_out)

