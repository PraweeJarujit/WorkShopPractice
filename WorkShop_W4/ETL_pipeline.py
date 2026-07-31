from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "workshop" / "retail_logs_2.csv"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
DB_PATH = OUTPUT_DIR / "retail_warehouse.db"

"""ETL Pipeline สำหรับ retail_logs_2.csv

ลำดับ: Extract -> Transform Dimensions -> Transform Fact -> Create Schema -> Load -> Verify
"""


# --------------------------------------------------------------------------
# Cleaning helpers
# --------------------------------------------------------------------------

def clean_text(value: object, default: str = "Unknown") -> str:
    """Trim whitespace, collapse internal spaces, Title Case. ใช้กับ
    Branch, Province, Region, Product_Name, Category ที่มีปัญหาตัวพิมพ์เล็ก/ใหญ่
    และช่องว่างไม่สม่ำเสมอ (เช่น 'BAKERY', ' Bakery ', 'bakery')."""
    if pd.isna(value) or str(value).strip() == "":
        return default
    return " ".join(str(value).strip().split()).title()


def clean_code(value: object, default: str = "UNKNOWN") -> str:
    """สำหรับรหัสสาขา (Store_Code) ที่ต้องเก็บเป็นตัวพิมพ์ใหญ่ ไม่ Title Case."""
    if pd.isna(value) or str(value).strip() == "":
        return default
    return str(value).strip().upper()


def clean_id(value: object, default: str = "UNKNOWN") -> str:
    """สำหรับ Sale_ID: ตัดช่องว่าง และบังคับตัวพิมพ์ใหญ่ (กันกรณี 'sale-00012' vs 'SALE-00012'
    ที่ระบบต้นทางต่างกันบันทึกมาไม่ตรงกัน)."""
    if pd.isna(value) or str(value).strip() == "":
        return default
    return str(value).strip().upper()


def clean_number(value: object) -> float | None:
    """แปลงข้อความให้เป็นตัวเลข ตัดสัญลักษณ์ที่ไม่ใช่ตัวเลข เช่น สกุลเงิน (฿, THB), เว้นวรรค,
    เครื่องหมายคอมมาคั่นหลักพัน (เช่น '1,250.00 THB' -> 1250.00)."""
    if pd.isna(value) or str(value).strip() == "":
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def clean_quantity(value: object) -> int | None:
    """ทำความสะอาด Quantity: ตัดค่าที่ไม่ใช่ตัวเลข และปัดเศษให้เป็นจำนวนเต็ม
    (ป้องกันกรณีค่าติดหน่วย เช่น '4 pcs')."""
    num = clean_number(value)
    if num is None:
        return None
    return int(round(num))


def parse_mixed_date(value: object) -> pd.Timestamp:
    """Sale_Date มาหลายรูปแบบปนกัน: 2026-03-15 / 17/05/2026 / 14-May-2026"""
    text = "" if pd.isna(value) else str(value).strip()
    for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"]:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return parsed
    return pd.NaT


# --------------------------------------------------------------------------
# Extract
# --------------------------------------------------------------------------

def extract() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    print(f"[Extract] raw rows={len(df):,}, duplicate sale_id={df.duplicated('sale_id').sum():,}")
    return df


# --------------------------------------------------------------------------
# Transform
# --------------------------------------------------------------------------

def transform(df: pd.DataFrame):
    # 0) ทำความสะอาด sale_id ก่อน เพื่อให้การตัดซ้ำ (natural key) แม่นยำ
    #    แม้ต้นทางจะบันทึกรหัสด้วยตัวพิมพ์ต่างกัน
    df = df.copy()
    df["sale_id"] = df["sale_id"].apply(clean_id)

    # 1) ตัดแถวที่ซ้ำกันทั้งหมด (เกิดจากการบันทึกซ้ำ) โดยยึด sale_id เป็น natural key
    df = df.drop_duplicates(subset=["sale_id"], keep="first").copy()

    # 2) ทำความสะอาดข้อความ: ลบช่องว่างเกิน / รวมตัวพิมพ์เล็ก-ใหญ่ให้เป็นมาตรฐานเดียว
    df["store_code"] = df["store_code"].apply(clean_code)
    df["branch"] = df["branch"].apply(clean_text)
    df["province"] = df["province"].apply(clean_text)
    df["region"] = df["region"].apply(clean_text)
    df["product_name"] = df["product_name"].apply(clean_text)
    df["category"] = df["category"].apply(clean_text)

    # 3) ทำความสะอาดตัวเลข/วันที่
    df["sale_date"] = df["sale_date"].apply(parse_mixed_date)
    df["quantity"] = df["quantity"].apply(clean_quantity)
    df["unit_price"] = df["unit_price"].apply(clean_number)
    df["discount_percent"] = df["discount_percent"].apply(clean_number).fillna(0.0)
    # ครอบเปอร์เซ็นต์ส่วนลดไม่ให้เกิน 100 หรือติดลบ (ป้องกันข้อมูลป้อนผิดพลาด)
    df["discount_percent"] = df["discount_percent"].clip(lower=0, upper=100)

    # 4) คำนวณยอดขายสุทธิหลังหักส่วนลด
    df["total_amount"] = (df["quantity"] * df["unit_price"] * (1 - df["discount_percent"] / 100)).round(2)

    # 5) ตัดแถวที่ไม่สมบูรณ์ / ไม่สมเหตุสมผลออก
    #    - วันที่แปลงไม่ได้ / ราคาไม่มีค่า / จำนวนแปลงไม่ได้ -> ทิ้ง
    #    - quantity ต้อง > 0, unit_price ต้อง >= 0 (กันค่าติดลบหรือ 0 ที่ไม่สมเหตุสมผลทางธุรกิจ)
    before = len(df)
    df = df.dropna(subset=["sale_date", "unit_price", "quantity"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)].copy()
    df["quantity"] = df["quantity"].astype(int)
    dropped = before - len(df)
    if dropped:
        print(f"[Transform] dropped {dropped:,} invalid/incomplete rows")

    # --- dim_location: 1 store_code ต้องมีค่า branch/province/region เดียวหลัง normalize ---
    dim_location = (
        df[["store_code", "branch", "province", "region"]]
        .drop_duplicates("store_code")
        .sort_values("store_code")
        .reset_index(drop=True)
    )
    dim_location.insert(0, "location_id", range(1, len(dim_location) + 1))

    # --- dim_product: 1 product_name ต้องมี category เดียวหลัง normalize ---
    dim_product = (
        df[["product_name", "category"]]
        .drop_duplicates("product_name")
        .sort_values(["category", "product_name"])
        .reset_index(drop=True)
    )
    dim_product.insert(0, "product_id", range(1, len(dim_product) + 1))

    # --- dim_date ---
    dim_date = (
        df[["sale_date"]]
        .drop_duplicates()
        .sort_values("sale_date")
        .reset_index(drop=True)
        .rename(columns={"sale_date": "full_date"})
    )
    dim_date["date_id"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
    dim_date["day"] = dim_date["full_date"].dt.day
    dim_date["month"] = dim_date["full_date"].dt.month
    dim_date["month_name"] = dim_date["full_date"].dt.month_name()
    dim_date["quarter"] = "Q" + dim_date["full_date"].dt.quarter.astype(str)
    dim_date["year"] = dim_date["full_date"].dt.year
    dim_date = dim_date[["date_id", "full_date", "day", "month", "month_name", "quarter", "year"]]

    # --- map ข้อมูลจริงกลับไปหา surrogate key ของแต่ละ dimension ---
    mapped = df.merge(dim_location[["location_id", "store_code"]], on="store_code", how="left", validate="many_to_one")
    mapped = mapped.merge(dim_product[["product_id", "product_name"]], on="product_name", how="left", validate="many_to_one")
    mapped = mapped.merge(dim_date[["date_id", "full_date"]], left_on="sale_date", right_on="full_date", how="left", validate="many_to_one")

    fact_sales = mapped[[
        "sale_id", "location_id", "product_id", "date_id",
        "quantity", "unit_price", "discount_percent", "total_amount",
    ]].rename(columns={"sale_id": "sale_id"})

    fact_sales[["location_id", "product_id", "date_id"]] = fact_sales[["location_id", "product_id", "date_id"]].astype(int)
    fact_sales["total_amount"] = fact_sales["total_amount"].round(2)

    print(
        f"[Transform] locations={len(dim_location)}, products={len(dim_product)}, "
        f"dates={len(dim_date)}, facts={len(fact_sales)}"
    )
    return dim_location, dim_product, dim_date, fact_sales


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------

def load(dim_location, dim_product, dim_date, fact_sales):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript("""
        DROP TABLE IF EXISTS fact_sales;
        DROP TABLE IF EXISTS dim_location;
        DROP TABLE IF EXISTS dim_product;
        DROP TABLE IF EXISTS dim_date;

        CREATE TABLE dim_location (
            location_id INTEGER PRIMARY KEY,
            store_code  TEXT NOT NULL UNIQUE,
            branch      TEXT NOT NULL,
            province    TEXT NOT NULL,
            region      TEXT NOT NULL
        );

        CREATE TABLE dim_product (
            product_id   INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL UNIQUE,
            category     TEXT NOT NULL
        );

        CREATE TABLE dim_date (
            date_id    INTEGER PRIMARY KEY,
            full_date  TEXT NOT NULL UNIQUE,
            day        INTEGER NOT NULL,
            month      INTEGER NOT NULL,
            month_name TEXT NOT NULL,
            quarter    TEXT NOT NULL,
            year       INTEGER NOT NULL
        );

        CREATE TABLE fact_sales (
            sale_id          TEXT PRIMARY KEY,
            location_id      INTEGER NOT NULL REFERENCES dim_location(location_id),
            product_id       INTEGER NOT NULL REFERENCES dim_product(product_id),
            date_id          INTEGER NOT NULL REFERENCES dim_date(date_id),
            quantity         INTEGER NOT NULL CHECK(quantity > 0),
            unit_price       REAL NOT NULL CHECK(unit_price >= 0),
            discount_percent REAL NOT NULL DEFAULT 0 CHECK(discount_percent >= 0 AND discount_percent <= 100),
            total_amount     REAL NOT NULL CHECK(total_amount >= 0)
        );
        """)
        dim_location.to_sql("dim_location", conn, if_exists="append", index=False)
        dim_product.to_sql("dim_product", conn, if_exists="append", index=False)
        dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
        fact_sales.to_sql("fact_sales", conn, if_exists="append", index=False)
        conn.commit()
    print(f"[Load] database={DB_PATH}")


# --------------------------------------------------------------------------
# Verify
# --------------------------------------------------------------------------

def verify():
    with sqlite3.connect(DB_PATH) as conn:
        # 1) ยอดขายรวม Top 5 สาขา
        top_branches = pd.read_sql_query(
            """
            SELECT l.branch, ROUND(SUM(f.total_amount), 2) AS total_sales
            FROM fact_sales f
            JOIN dim_location l ON f.location_id = l.location_id
            GROUP BY l.location_id, l.branch
            ORDER BY total_sales DESC
            LIMIT 5;
            """,
            conn,
        )
        print("[Verify] Top 5 branches by total sales")
        print(top_branches.to_string(index=False))

        # 2) ตรวจสอบจำนวนแถวในแต่ละตาราง เพื่อยืนยันว่าโหลดครบ
        counts = pd.read_sql_query(
            """
            SELECT 'dim_location' AS table_name, COUNT(*) AS rows FROM dim_location
            UNION ALL SELECT 'dim_product', COUNT(*) FROM dim_product
            UNION ALL SELECT 'dim_date', COUNT(*) FROM dim_date
            UNION ALL SELECT 'fact_sales', COUNT(*) FROM fact_sales;
            """,
            conn,
        )
        print("\n[Verify] Row counts per table")
        print(counts.to_string(index=False))

        # 3) ตรวจสอบว่าไม่มี orphan foreign key (fact ที่ join ไม่เจอ dimension)
        orphans = pd.read_sql_query(
            """
            SELECT COUNT(*) AS orphan_rows
            FROM fact_sales f
            LEFT JOIN dim_location l ON f.location_id = l.location_id
            LEFT JOIN dim_product p ON f.product_id = p.product_id
            LEFT JOIN dim_date d ON f.date_id = d.date_id
            WHERE l.location_id IS NULL OR p.product_id IS NULL OR d.date_id IS NULL;
            """,
            conn,
        )
        print("\n[Verify] Orphan fact rows (should be 0)")
        print(orphans.to_string(index=False))


if __name__ == "__main__":
    raw = extract()
    dimensions_and_fact = transform(raw)
    load(*dimensions_and_fact)
    verify()
    print("ETL Pipeline run successfully!")