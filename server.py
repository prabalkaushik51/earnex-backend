from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

import os
import uuid
import logging
import jwt
import bcrypt
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Literal
from fastapi import FastAPI, APIRouter, HTTPException, Depends, Request, Response, Query
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field, EmailStr, ConfigDict

# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

JWT_SECRET = os.environ["JWT_SECRET"]
JWT_ALG = "HS256"
ACCESS_TOKEN_MIN = 60 * 24  # 1 day for convenience

app = FastAPI(title="Earnex API")
api = APIRouter(prefix="/api")

logger = logging.getLogger("earnex")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return now_utc().isoformat()


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        return False


def create_token(user_id: str, email: str, role: str) -> str:
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": now_utc() + timedelta(minutes=ACCESS_TOKEN_MIN),
        "type": "access",
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)


def public_user(u: dict) -> dict:
    return {
        "id": u["id"],
        "email": u["email"],
        "name": u.get("name", ""),
        "role": u["role"],
        "trust_score": u.get("trust_score", 50),
        "wallet_balance": u.get("wallet_balance", 0),
        "total_earnings": u.get("total_earnings", 0),
        "pending_earnings": u.get("pending_earnings", 0),
        "approved": u.get("approved", True),
        "cod_orders_used": u.get("cod_orders_used", 0),
        "is_demo": u.get("is_demo", False),
        "created_at": u.get("created_at"),
    }


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class RegisterIn(BaseModel):
    name: str
    email: EmailStr
    password: str = Field(min_length=6)
    role: Literal["promoter", "seller"]


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class ProductIn(BaseModel):
    name: str
    description: str = ""
    price: float
    prepaid_price: Optional[float] = None  # if not provided, computed from PREPAID_DISCOUNT
    commission_pct: float = Field(ge=0, le=80)
    images: List[str] = []
    category: str = "General"
    stock: int = 100


class ProductUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    price: Optional[float] = None
    prepaid_price: Optional[float] = None
    commission_pct: Optional[float] = None
    images: Optional[List[str]] = None
    category: Optional[str] = None
    stock: Optional[int] = None
    status: Optional[Literal["active", "inactive"]] = None


class CustomerInfo(BaseModel):
    name: str
    phone: str
    address: str


class OrderIn(BaseModel):
    product_id: str
    quantity: int = 1
    payment_type: Literal["cod", "prepaid"]
    customer: CustomerInfo
    ref: Optional[str] = None  # promoter user id from URL


class OrderStatusUpdate(BaseModel):
    status: Literal["pending", "shipped", "delivered", "rto"]
    tracking_id: Optional[str] = None


class TrustAdjust(BaseModel):
    delta: int


# ----------------------------------------------------------------------------
# Auth dependencies
# ----------------------------------------------------------------------------
async def get_current_user(request: Request) -> dict:
    token = request.cookies.get("access_token")
    if not token:
        h = request.headers.get("Authorization", "")
        if h.startswith("Bearer "):
            token = h[7:]
    if not token:
        raise HTTPException(401, "Not authenticated")
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")
    user = await db.users.find_one({"id": payload["sub"]}, {"_id": 0})
    if not user:
        raise HTTPException(401, "User not found")
    return user


def require_role(*roles):
    async def _dep(user: dict = Depends(get_current_user)):
        if user["role"] not in roles:
            raise HTTPException(403, f"Requires role: {','.join(roles)}")
        return user

    return _dep


def set_auth_cookie(response: Response, token: str):
    response.set_cookie(
        "access_token",
        token,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=ACCESS_TOKEN_MIN * 60,
        path="/",
    )


# ----------------------------------------------------------------------------
# Auth endpoints
# ----------------------------------------------------------------------------
@api.post("/auth/register")
async def register(body: RegisterIn, response: Response):
    email = body.email.lower()
    if await db.users.find_one({"email": email}):
        raise HTTPException(400, "Email already registered")
    user = {
        "id": str(uuid.uuid4()),
        "email": email,
        "name": body.name.strip(),
        "password_hash": hash_password(body.password),
        "role": body.role,
        "trust_score": 50,
        "wallet_balance": 0.0,
        "total_earnings": 0.0,
        "pending_earnings": 0.0,
        "cod_orders_used": 0,
        "approved": body.role == "promoter",  # sellers need approval
        "is_demo": False,
        "created_at": now_iso(),
    }
    await db.users.insert_one(user)
    token = create_token(user["id"], user["email"], user["role"])
    set_auth_cookie(response, token)
    return {"user": public_user(user), "token": token}


@api.post("/auth/login")
async def login(body: LoginIn, response: Response):
    email = body.email.lower()
    u = await db.users.find_one({"email": email}, {"_id": 0})
    if not u or not verify_password(body.password, u["password_hash"]):
        raise HTTPException(401, "Invalid email or password")
    token = create_token(u["id"], u["email"], u["role"])
    set_auth_cookie(response, token)
    return {"user": public_user(u), "token": token}


@api.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie("access_token", path="/")
    return {"ok": True}


@api.get("/auth/me")
async def me(user: dict = Depends(get_current_user)):
    return public_user(user)


# ----------------------------------------------------------------------------
# Products
# ----------------------------------------------------------------------------
def _prepaid_price(price: float, prepaid_override: Optional[float]) -> float:
    if prepaid_override is not None:
        return float(prepaid_override)
    discount = float(os.environ.get("PREPAID_DISCOUNT", "50"))
    return max(0.0, round(price - discount, 2))


@api.get("/products")
async def list_products(category: Optional[str] = None, q: Optional[str] = None, demo: Optional[bool] = None):
    filt: dict = {"status": "active"}
    if category:
        filt["category"] = category
    if q:
        filt["name"] = {"$regex": q, "$options": "i"}
    if demo is not None:
        filt["is_demo"] = demo
    products = await db.products.find(filt, {"_id": 0}).sort("created_at", -1).to_list(200)
    return products


@api.get("/products/{pid}")
async def get_product(pid: str):
    p = await db.products.find_one({"id": pid}, {"_id": 0})
    if not p:
        raise HTTPException(404, "Product not found")
    seller = await db.users.find_one({"id": p["seller_id"]}, {"_id": 0})
    p["seller_name"] = seller.get("name", "Seller") if seller else "Seller"
    return p


@api.post("/products")
async def create_product(body: ProductIn, user: dict = Depends(require_role("seller", "admin"))):
    if user["role"] == "seller" and not user.get("approved", False):
        raise HTTPException(403, "Seller account pending admin approval")
    p = {
        "id": str(uuid.uuid4()),
        "seller_id": user["id"],
        "name": body.name,
        "description": body.description,
        "price": float(body.price),
        "prepaid_price": _prepaid_price(body.price, body.prepaid_price),
        "commission_pct": float(body.commission_pct),
        "images": body.images or [],
        "category": body.category,
        "stock": body.stock,
        "status": "active",
        "is_demo": False,
        "created_at": now_iso(),
    }
    await db.products.insert_one(p)
    p.pop("_id", None)
    return p


@api.patch("/products/{pid}")
async def update_product(pid: str, body: ProductUpdate, user: dict = Depends(require_role("seller", "admin"))):
    p = await db.products.find_one({"id": pid})
    if not p:
        raise HTTPException(404, "Product not found")
    if user["role"] == "seller" and p["seller_id"] != user["id"]:
        raise HTTPException(403, "Not your product")
    update = {k: v for k, v in body.model_dump(exclude_none=True).items()}
    if "price" in update or "prepaid_price" in update:
        new_price = update.get("price", p["price"])
        # Only honour prepaid override when user explicitly passes one in this PATCH.
        new_prepaid_override = update.get("prepaid_price")  # None if not supplied
        update["prepaid_price"] = _prepaid_price(new_price, new_prepaid_override)
    await db.products.update_one({"id": pid}, {"$set": update})
    np = await db.products.find_one({"id": pid}, {"_id": 0})
    return np


@api.delete("/products/{pid}")
async def delete_product(pid: str, user: dict = Depends(require_role("seller", "admin"))):
    p = await db.products.find_one({"id": pid})
    if not p:
        raise HTTPException(404, "Product not found")
    if user["role"] == "seller" and p["seller_id"] != user["id"]:
        raise HTTPException(403, "Not your product")
    await db.products.delete_one({"id": pid})
    return {"ok": True}


@api.get("/seller/products")
async def my_products(user: dict = Depends(require_role("seller"))):
    return await db.products.find({"seller_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(200)


# ----------------------------------------------------------------------------
# Referrals
# ----------------------------------------------------------------------------
@api.post("/referrals/track")
async def track_click(product_id: str = Query(...), ref: str = Query(...)):
    await db.referrals.update_one(
        {"product_id": product_id, "promoter_id": ref},
        {"$inc": {"clicks": 1}, "$setOnInsert": {"conversions": 0, "created_at": now_iso()}},
        upsert=True,
    )
    return {"ok": True}


@api.get("/referrals/me")
async def my_referrals(user: dict = Depends(require_role("promoter"))):
    items = await db.referrals.find({"promoter_id": user["id"]}, {"_id": 0}).to_list(200)
    return items


# ----------------------------------------------------------------------------
# Orders
# ----------------------------------------------------------------------------
async def _get_promoter(ref: Optional[str]) -> Optional[dict]:
    if not ref:
        return None
    return await db.users.find_one({"id": ref, "role": "promoter"}, {"_id": 0})


@api.post("/orders")
async def place_order(body: OrderIn):
    product = await db.products.find_one({"id": body.product_id}, {"_id": 0})
    if not product or product.get("status") != "active":
        raise HTTPException(404, "Product unavailable")

    promoter = await _get_promoter(body.ref)

    # COD limit for new promoters (low trust)
    if body.payment_type == "cod" and promoter:
        cod_limit = int(os.environ.get("COD_NEW_PROMOTER_LIMIT", "5"))
        high_trust = int(os.environ.get("TRUST_HIGH_THRESHOLD", "70"))
        if promoter.get("trust_score", 50) < high_trust and promoter.get("cod_orders_used", 0) >= cod_limit:
            raise HTTPException(400, "COD limit reached for this promoter. Try prepaid.")

    qty = max(1, body.quantity)
    unit_price = float(product["price"]) if body.payment_type == "cod" else float(product["prepaid_price"])
    total = round(unit_price * qty, 2)
    commission_amount = round(total * float(product["commission_pct"]) / 100.0, 2) if promoter else 0.0

    order = {
        "id": str(uuid.uuid4()),
        "product_id": product["id"],
        "product_name": product["name"],
        "product_image": (product.get("images") or [None])[0],
        "seller_id": product["seller_id"],
        "promoter_id": promoter["id"] if promoter else None,
        "quantity": qty,
        "unit_price": unit_price,
        "total_amount": total,
        "payment_type": body.payment_type,
        "payment_status": "pending",  # COD: pending until delivered; prepaid: pending until paid
        "commission_pct": product["commission_pct"],
        "commission_amount": commission_amount,
        "commission_credited": False,
        "status": "pending",
        "tracking_id": None,
        "customer": body.customer.model_dump(),
        "is_demo": False,
        "created_at": now_iso(),
    }
    await db.orders.insert_one(order)

    # update referral conversions
    if promoter:
        await db.referrals.update_one(
            {"product_id": product["id"], "promoter_id": promoter["id"]},
            {"$inc": {"conversions": 1}, "$setOnInsert": {"clicks": 0, "created_at": now_iso()}},
            upsert=True,
        )
        # update promoter pending earnings & cod count
        inc: dict = {"pending_earnings": commission_amount}
        if body.payment_type == "cod":
            inc["cod_orders_used"] = 1
        await db.users.update_one({"id": promoter["id"]}, {"$inc": inc})

    order.pop("_id", None)
    return order


@api.get("/orders/mine")
async def my_orders(user: dict = Depends(get_current_user)):
    if user["role"] == "seller":
        items = await db.orders.find({"seller_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(500)
    elif user["role"] == "promoter":
        items = await db.orders.find({"promoter_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(500)
    else:
        items = await db.orders.find({}, {"_id": 0}).sort("created_at", -1).to_list(1000)
    return items


@api.patch("/orders/{oid}/status")
async def update_order_status(oid: str, body: OrderStatusUpdate, user: dict = Depends(require_role("seller", "admin"))):
    order = await db.orders.find_one({"id": oid})
    if not order:
        raise HTTPException(404, "Order not found")
    if user["role"] == "seller" and order["seller_id"] != user["id"]:
        raise HTTPException(403, "Not your order")

    update = {"status": body.status}
    if body.tracking_id:
        update["tracking_id"] = body.tracking_id

    # Commission credit & trust score logic
    if body.status == "delivered" and not order.get("commission_credited"):
        update["commission_credited"] = True
        update["payment_status"] = "paid"
        if order.get("promoter_id"):
            await db.users.update_one(
                {"id": order["promoter_id"]},
                {
                    "$inc": {
                        "pending_earnings": -order["commission_amount"],
                        "wallet_balance": order["commission_amount"],
                        "total_earnings": order["commission_amount"],
                        "trust_score": 2,
                    }
                },
            )
            await db.users.update_one(
                {"id": order["promoter_id"], "trust_score": {"$gt": 100}},
                {"$set": {"trust_score": 100}},
            )
    elif body.status == "rto":
        if order.get("promoter_id") and not order.get("commission_credited"):
            await db.users.update_one(
                {"id": order["promoter_id"]},
                {"$inc": {"pending_earnings": -order["commission_amount"], "trust_score": -5}},
            )
            await db.users.update_one(
                {"id": order["promoter_id"], "trust_score": {"$lt": 0}},
                {"$set": {"trust_score": 0}},
            )

    await db.orders.update_one({"id": oid}, {"$set": update})
    no = await db.orders.find_one({"id": oid}, {"_id": 0})
    return no


# ----------------------------------------------------------------------------
# Dashboards
# ----------------------------------------------------------------------------
@api.get("/promoter/dashboard")
async def promoter_dashboard(user: dict = Depends(require_role("promoter"))):
    week_ago = (now_utc() - timedelta(days=7)).isoformat()
    week_orders = await db.orders.find(
        {"promoter_id": user["id"], "created_at": {"$gte": week_ago}}, {"_id": 0}
    ).to_list(500)
    week_earnings = sum(o["commission_amount"] for o in week_orders if o.get("status") == "delivered")
    delivered = sum(1 for o in week_orders if o.get("status") == "delivered")
    refs = await db.referrals.find({"promoter_id": user["id"]}, {"_id": 0}).to_list(200)
    total_clicks = sum(r.get("clicks", 0) for r in refs)
    total_conversions = sum(r.get("conversions", 0) for r in refs)
    activity = await db.orders.find({"promoter_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(10)
    return {
        "user": public_user(user),
        "week_earnings": week_earnings,
        "week_orders_delivered": delivered,
        "week_target": 1000,
        "total_clicks": total_clicks,
        "total_conversions": total_conversions,
        "recent_orders": activity,
    }


@api.get("/seller/dashboard")
async def seller_dashboard(user: dict = Depends(require_role("seller"))):
    products = await db.products.find({"seller_id": user["id"]}, {"_id": 0}).to_list(200)
    orders = await db.orders.find({"seller_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(500)
    revenue = sum(o["total_amount"] for o in orders if o.get("status") == "delivered")
    by_status: dict = {"pending": 0, "shipped": 0, "delivered": 0, "rto": 0}
    for o in orders:
        by_status[o.get("status", "pending")] = by_status.get(o.get("status", "pending"), 0) + 1
    return {
        "user": public_user(user),
        "products_count": len(products),
        "orders_count": len(orders),
        "revenue": revenue,
        "by_status": by_status,
        "recent_orders": orders[:10],
    }


@api.get("/admin/dashboard")
async def admin_dashboard(user: dict = Depends(require_role("admin"))):
    users_count = await db.users.count_documents({})
    sellers_pending = await db.users.count_documents({"role": "seller", "approved": False})
    products_count = await db.products.count_documents({})
    orders_count = await db.orders.count_documents({})
    revenue_pipe = await db.orders.aggregate(
        [{"$match": {"status": "delivered"}}, {"$group": {"_id": None, "v": {"$sum": "$total_amount"}}}]
    ).to_list(1)
    return {
        "users_count": users_count,
        "sellers_pending": sellers_pending,
        "products_count": products_count,
        "orders_count": orders_count,
        "revenue": revenue_pipe[0]["v"] if revenue_pipe else 0,
    }


@api.get("/admin/users")
async def admin_users(role: Optional[str] = None, user: dict = Depends(require_role("admin"))):
    filt: dict = {}
    if role:
        filt["role"] = role
    users = await db.users.find(filt, {"_id": 0, "password_hash": 0}).sort("created_at", -1).to_list(500)
    return users


@api.post("/admin/sellers/{uid}/approve")
async def approve_seller(uid: str, user: dict = Depends(require_role("admin"))):
    res = await db.users.update_one({"id": uid, "role": "seller"}, {"$set": {"approved": True}})
    if res.matched_count == 0:
        raise HTTPException(404, "Seller not found")
    return {"ok": True}


@api.post("/admin/users/{uid}/trust")
async def adjust_trust(uid: str, body: TrustAdjust, user: dict = Depends(require_role("admin"))):
    u = await db.users.find_one({"id": uid})
    if not u:
        raise HTTPException(404, "User not found")
    new_score = max(0, min(100, u.get("trust_score", 50) + body.delta))
    await db.users.update_one({"id": uid}, {"$set": {"trust_score": new_score}})
    return {"trust_score": new_score}


@api.post("/admin/users/{uid}/payout")
async def payout(uid: str, user: dict = Depends(require_role("admin"))):
    u = await db.users.find_one({"id": uid})
    if not u:
        raise HTTPException(404, "User not found")
    amount = u.get("wallet_balance", 0)
    if amount <= 0:
        raise HTTPException(400, "No balance to pay out")
    await db.users.update_one({"id": uid}, {"$set": {"wallet_balance": 0}})
    await db.payouts.insert_one(
        {
            "id": str(uuid.uuid4()),
            "user_id": uid,
            "amount": amount,
            "status": "paid",
            "created_at": now_iso(),
        }
    )
    return {"ok": True, "amount": amount}


# ----------------------------------------------------------------------------
# Demo data
# ----------------------------------------------------------------------------
DEMO_PRODUCTS = [
    {
        "name": "Premium Wireless Earbuds",
        "description": "Crystal clear sound with active noise cancellation. 24h battery.",
        "price": 1499,
        "commission_pct": 18,
        "category": "Electronics",
        "images": ["https://images.unsplash.com/photo-1590658268037-6bf12165a8df?w=800"],
    },
    {
        "name": "Organic Honey 500g",
        "description": "Pure forest honey, raw & unprocessed. Sourced from Himalayan beekeepers.",
        "price": 549,
        "commission_pct": 25,
        "category": "Grocery",
        "images": ["https://images.unsplash.com/photo-1587049352846-4a222e784d38?w=800"],
    },
    {
        "name": "Handcrafted Leather Wallet",
        "description": "Genuine leather, slim profile, RFID protected. 6 card slots.",
        "price": 899,
        "commission_pct": 22,
        "category": "Fashion",
        "images": ["https://images.unsplash.com/photo-1627123424574-724758594e93?w=800"],
    },
    {
        "name": "Ayurvedic Hair Oil 200ml",
        "description": "16 herbs blended in cold-pressed coconut oil. Reduces hair fall.",
        "price": 399,
        "commission_pct": 30,
        "category": "Beauty",
        "images": ["https://images.unsplash.com/photo-1556228720-195a672e8a03?w=800"],
    },
    {
        "name": "Steel Insulated Bottle 1L",
        "description": "Keeps cold for 24h, hot for 12h. Eco-friendly, BPA-free.",
        "price": 699,
        "commission_pct": 15,
        "category": "Lifestyle",
        "images": ["https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=800"],
    },
    {
        "name": "Cotton Yoga Mat",
        "description": "Premium handwoven cotton, anti-slip backing. 6mm thick.",
        "price": 1299,
        "commission_pct": 20,
        "category": "Fitness",
        "images": ["https://images.unsplash.com/photo-1599447421416-3414500d18a5?w=800"],
    },
]


async def seed_admin():
    email = os.environ.get("ADMIN_EMAIL", "admin@earnex.co.in").lower()
    pw = os.environ.get("ADMIN_PASSWORD", "Admin@123")
    existing = await db.users.find_one({"email": email})
    if existing is None:
        await db.users.insert_one(
            {
                "id": str(uuid.uuid4()),
                "email": email,
                "name": "Earnex Admin",
                "password_hash": hash_password(pw),
                "role": "admin",
                "trust_score": 100,
                "wallet_balance": 0,
                "total_earnings": 0,
                "pending_earnings": 0,
                "cod_orders_used": 0,
                "approved": True,
                "is_demo": False,
                "created_at": now_iso(),
            }
        )
        logger.info("Seeded admin user: %s", email)
    elif not verify_password(pw, existing["password_hash"]):
        await db.users.update_one({"email": email}, {"$set": {"password_hash": hash_password(pw)}})
        logger.info("Updated admin password from env")


async def seed_demo():
    if await db.products.count_documents({"is_demo": True}) > 0:
        return
    seller = await db.users.find_one({"email": "demo.seller@earnex.co.in"})
    if not seller:
        seller = {
            "id": str(uuid.uuid4()),
            "email": "demo.seller@earnex.co.in",
            "name": "Demo Seller",
            "password_hash": hash_password("Demo@123"),
            "role": "seller",
            "trust_score": 80,
            "wallet_balance": 0,
            "total_earnings": 0,
            "pending_earnings": 0,
            "cod_orders_used": 0,
            "approved": True,
            "is_demo": True,
            "created_at": now_iso(),
        }
        await db.users.insert_one(seller)
    promoter = await db.users.find_one({"email": "demo.promoter@earnex.co.in"})
    if not promoter:
        promoter = {
            "id": str(uuid.uuid4()),
            "email": "demo.promoter@earnex.co.in",
            "name": "Demo Promoter",
            "password_hash": hash_password("Demo@123"),
            "role": "promoter",
            "trust_score": 65,
            "wallet_balance": 240,
            "total_earnings": 240,
            "pending_earnings": 180,
            "cod_orders_used": 2,
            "approved": True,
            "is_demo": True,
            "created_at": now_iso(),
        }
        await db.users.insert_one(promoter)
    for p in DEMO_PRODUCTS:
        await db.products.insert_one(
            {
                "id": str(uuid.uuid4()),
                "seller_id": seller["id"],
                "name": p["name"],
                "description": p["description"],
                "price": float(p["price"]),
                "prepaid_price": _prepaid_price(p["price"], None),
                "commission_pct": float(p["commission_pct"]),
                "images": p["images"],
                "category": p["category"],
                "stock": 100,
                "status": "active",
                "is_demo": True,
                "created_at": now_iso(),
            }
        )
    logger.info("Seeded %d demo products", len(DEMO_PRODUCTS))


@api.post("/admin/demo/seed")
async def admin_seed_demo(user: dict = Depends(require_role("admin"))):
    await seed_demo()
    return {"ok": True}


@api.post("/admin/demo/clear")
async def admin_clear_demo(user: dict = Depends(require_role("admin"))):
    await db.products.delete_many({"is_demo": True})
    demo_users = await db.users.find({"is_demo": True}, {"id": 1, "_id": 0}).to_list(100)
    ids = [u["id"] for u in demo_users]
    await db.users.delete_many({"is_demo": True})
    await db.orders.delete_many({"$or": [{"promoter_id": {"$in": ids}}, {"seller_id": {"$in": ids}}]})
    await db.referrals.delete_many({"promoter_id": {"$in": ids}})
    return {"ok": True}


# ----------------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------------
@api.get("/")
async def root():
    return {"message": "Earnex API", "version": "1.0"}


@api.get("/motivation")
async def motivation():
    msgs = [
        "Your first ₹100 starts here",
        "Consistency beats luck",
        "You're closer than you think",
        "Someone just made a sale",
        "One share away from your next payout",
    ]
    import random
    return {"message": random.choice(msgs)}


# ----------------------------------------------------------------------------
# App startup
# ----------------------------------------------------------------------------
@app.on_event("startup")
async def on_startup():
    await db.users.create_index("email", unique=True)
    await db.users.create_index("role")
    await db.products.create_index("seller_id")
    await db.products.create_index("category")
    await db.orders.create_index("promoter_id")
    await db.orders.create_index("seller_id")
    await db.referrals.create_index([("product_id", 1), ("promoter_id", 1)], unique=True)
    await seed_admin()
    await seed_demo()


@app.on_event("shutdown")
async def on_shutdown():
    client.close()


app.include_router(api)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
