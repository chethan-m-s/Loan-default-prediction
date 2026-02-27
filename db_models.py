"""
db_models.py — ORM Models
"""

import json
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime
from database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id            = Column(Integer, primary_key=True, index=True)
    mode          = Column(String(10), nullable=False)   # "preloan" or "postloan"
    input_json    = Column(Text, nullable=False)
    probability   = Column(Float, nullable=False)
    risk_category = Column(String(20), nullable=False)
    created_at    = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "mode": self.mode,
            "input": json.loads(self.input_json),
            "probability": self.probability,
            "risk_category": self.risk_category,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
