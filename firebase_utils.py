"""
Firebase utilities for state management and real-time data streaming.
Handles Firestore database operations with error recovery.
"""
import json
import time
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter
import firebase_admin
from firebase_admin import credentials, firestore
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import config

logger = structlog.get_logger()

class FirebaseManager:
    """Manages Firebase connection and operations with retry logic."""
    
    _instance: Optional['FirebaseManager'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._initialize_firebase()
            self.db: Optional[firestore.Client] = None
            self._initialized = True