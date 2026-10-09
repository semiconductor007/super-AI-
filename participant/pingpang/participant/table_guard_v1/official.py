"""Official ball detector plus A0 event method and table agreement guard."""
from participant.official_contact_v1.solution import Solution as Base
from .guard import install_guard


class Solution(Base):
    def prepare(self, context):
        super().prepare(context)
        install_guard(self, context)
