
import sqlite3
import hashlib
import secrets
import hmac
import os
import jwt

from pathlib import Path
from datetime import datetime, timedelta, timezone
from contextlib import closing
from dotenv import load_dotenv

from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

load_dotenv(ROOT / ".env")

SECRET_KEY = os.getenv("JWT_SECRET")

if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET is missing.")

ALGORITHM = "HS256"

router = APIRouter(
    prefix="/api/auth",
    tags=["Authentication"]
)

security = HTTPBearer()


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# Registration model

class RegisterRequest(BaseModel):

    full_name: str = Field(
        min_length=2, max_length=100
    )

    email: str = Field(
        min_length=5, max_length=254
    )

    password: str = Field(
        min_length=8, max_length=128
    )


# Login model

class LoginRequest(BaseModel):

    email: str = Field(max_length=254)
    password: str = Field(max_length=128)


# Secure password hashing

def hash_password(password):

    salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        600000
    ).hex()

    return salt + ":" + password_hash


def verify_password(password, stored_hash):

    salt, original_hash = stored_hash.split(":", 1)

    calculated_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        600000
    ).hex()

    return hmac.compare_digest(
        calculated_hash,
        original_hash
    )


# Generate authentication token

def create_token(user_id):

    payload = {
        "sub": str(user_id),
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc)
        + timedelta(hours=8)
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


# Identify the authenticated user

def get_current_user(
    credentials: HTTPAuthorizationCredentials
    = Depends(security)
):

    try:

        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp", "iat"]}
        )

        user_id = int(payload["sub"])

    except (jwt.InvalidTokenError, ValueError, KeyError):

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token."
        )

    with closing(get_connection()) as conn:

        user = conn.execute("""
            SELECT user_id, full_name, email, role
            FROM users
            WHERE user_id = ?
        """, (user_id,)).fetchone()

    if user is None:

        raise HTTPException(
            status_code=401,
            detail="User not found."
        )

    return dict(user)


# Registration endpoint

@router.post("/register", status_code=201)
def register(request: RegisterRequest):

    email = request.email.strip().lower()
    name = request.full_name.strip()

    if "@" not in email or len(name) < 2:

        raise HTTPException(
            status_code=400,
            detail="Invalid name or email."
        )

    password_hash = hash_password(
        request.password
    )

    try:

        with closing(get_connection()) as conn:
            with conn:

                cursor = conn.execute("""
                    INSERT INTO users (
                        full_name,
                        email,
                        password_hash,
                        role
                    )
                    VALUES (?, ?, ?, ?)
                """, (
                    name,
                    email,
                    password_hash,
                    "student"
                ))

                user_id = cursor.lastrowid

    except sqlite3.IntegrityError:

        raise HTTPException(
            status_code=409,
            detail="Email already registered."
        )

    return {
        "message": "Registration successful",
        "user_id": user_id,
        "access_token": create_token(user_id),
        "token_type": "bearer"
    }


# Login endpoint

@router.post("/login")
def login(request: LoginRequest):

    email = request.email.strip().lower()

    with closing(get_connection()) as conn:

        user = conn.execute("""
            SELECT *
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

    if user is None or not verify_password(
        request.password,
        user["password_hash"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password."
        )

    return {
        "message": "Login successful",
        "access_token": create_token(
            user["user_id"]
        ),
        "token_type": "bearer",
        "user": {
            "user_id": user["user_id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "role": user["role"]
        }
    }


# Current user profile

@router.get("/me")
def profile(
    user: dict = Depends(get_current_user)
):

    return user
