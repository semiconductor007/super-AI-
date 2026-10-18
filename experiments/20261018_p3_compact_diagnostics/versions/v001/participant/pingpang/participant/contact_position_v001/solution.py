"""Explicit P1 entry; all parent algorithms and serialization remain intact."""
from ..contact_pair_v001.solution import Solution as Parent
from .position import install_position_forward


class Solution(Parent):
    def prepare(self, context):
        super().prepare(context)
        info = install_position_forward(self.engine.z)
        context.info.update(contact_position_version='v001',
                            contact_position_adapter=info)
