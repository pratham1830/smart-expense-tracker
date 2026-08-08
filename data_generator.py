import os
import random
from datetime import datetime, timedelta
import pandas as pd

# Categories and sample vendor descriptions with price ranges
VENDOR_CATEGORIES = {
    "Food & Dining": [
        ("Starbucks Coffee", 4.50, 15.00),
        ("Chipotle Mexican Grill", 10.00, 25.00),
        ("Trader Joe's Grocery", 30.00, 120.00),
        ("Whole Foods Market", 40.00, 150.00),
        ("McDonald's", 6.00, 18.00),
        ("Uber Eats Order", 15.00, 45.00),
        ("DoorDash Food Delivery", 18.00, 50.00),
        ("Domino's Pizza", 12.00, 35.00),
        ("Dunkin' Donuts", 3.50, 14.00),
        ("Local Diner & Cafe", 8.00, 30.00),
        ("Subway Sandwiches", 7.00, 16.00),
        ("Sweetgreen Salad", 13.00, 22.00),
    ],
    "Transportation": [
        ("Uber Trip", 12.00, 45.00),
        ("Lyft Ride", 10.00, 40.00),
        ("Chevron Gas Station", 25.00, 65.00),
        ("Shell Oil Station", 30.00, 70.00),
        ("MTA Subway Transit Card", 10.00, 34.00),
        ("City Meter Parking", 2.50, 15.00),
        ("Amtrak Train Ticket", 45.00, 150.00),
        ("BP Gas Station", 20.00, 60.00),
        ("Auto Repair Shop", 80.00, 350.00),
        ("EZPass Toll Charge", 5.00, 25.00),
    ],
    "Shopping": [
        ("Amazon.com Purchase", 12.00, 180.00),
        ("Target Department Store", 25.00, 140.00),
        ("Walmart Supercenter", 20.00, 130.00),
        ("Apple Store Accessories", 29.00, 299.00),
        ("Nike Shoes Store", 60.00, 160.00),
        ("Best Buy Electronics", 35.00, 250.00),
        ("Zara Apparel", 30.00, 110.00),
        ("IKEA Home Goods", 20.00, 220.00),
        ("eBay Online Purchase", 10.00, 85.00),
        ("H&M Clothing", 15.00, 75.00),
    ],
    "Entertainment": [
        ("Netflix Monthly Subscription", 15.49, 19.99),
        ("Spotify Music Premium", 10.99, 16.99),
        ("AMC Theatres Movie Ticket", 14.00, 40.00),
        ("Steam Games Purchase", 9.99, 59.99),
        ("PlayStation Network Store", 19.99, 69.99),
        ("Ticketmaster Concert", 65.00, 250.00),
        ("Disney+ Subscription", 13.99, 13.99),
        ("Hulu Streaming", 14.99, 14.99),
        ("Local Bowling Alley", 18.00, 45.00),
    ],
    "Bills & Utilities": [
        ("ConEdison Electric Power", 60.00, 180.00),
        ("AT&T Wireless Mobile Bill", 55.00, 110.00),
        ("Comcast Xfinity Internet", 50.00, 90.00),
        ("City Water Utility", 30.00, 75.00),
        ("State Farm Car Insurance", 110.00, 220.00),
        ("Monthly Apartment Rent Payment", 850.00, 1450.00),
        ("National Grid Natural Gas", 40.00, 120.00),
    ],
    "Healthcare": [
        ("CVS Pharmacy Store", 8.00, 45.00),
        ("Walgreens Health & Wellness", 10.00, 50.00),
        ("Quest Diagnostics Lab", 35.00, 120.00),
        ("Dental Care Clinic Copay", 30.00, 90.00),
        ("Vision Care Eye Exam", 40.00, 150.00),
        ("Doctor Office Visit Copay", 25.00, 50.00),
    ]
}


def generate_expenses(num_records: int = 400) -> pd.DataFrame:
    """Generates synthetic expense records over the past 6 months."""
    records = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    
    for _ in range(num_records):
        category = random.choice(list(VENDOR_CATEGORIES.keys()))
        vendor_info = random.choice(VENDOR_CATEGORIES[category])
        vendor_name, min_price, max_price = vendor_info
        
        # Add slight random variations to description
        variations = [
            vendor_name,
            f"{vendor_name} #{random.randint(100, 999)}",
            f"{vendor_name.upper()}",
            f"POS DEBIT - {vendor_name}",
            f"{vendor_name} STORE",
        ]
        description = random.choice(variations)
        amount = round(random.uniform(min_price, max_price), 2)
        
        # Random date within the 180 day window
        random_days = random.randint(0, 180)
        date = (start_date + timedelta(days=random_days)).strftime("%Y-%m-%d")
        
        records.append({
            "Date": date,
            "Description": description,
            "Amount": amount,
            "Category": category
        })
        
    df = pd.DataFrame(records)
    df.sort_values(by="Date", ascending=False, inplace=True)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "sample_expenses.csv")
    df_sample = generate_expenses(400)
    df_sample.to_csv(out_path, index=False)
    print(f"✅ Generated {len(df_sample)} sample expense records saved to '{out_path}'.")
    print(df_sample.head())
