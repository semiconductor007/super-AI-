"""A0 trained ball detector with conservative table agreement guard."""
from participant.contact_lazy_v3.solution import Solution as Base
from .guard import install_guard


class Solution(Base):
    def prepare(self, context):
        super().prepare(context)
        install_guard(self, context)
