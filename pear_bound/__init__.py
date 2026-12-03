"""PEAR-bound: inference-time context management for PEAR, loaded into PEAR's agent loop without editing PEAR.

    loop.py            the agent loop PEAR loads (configs/agent_loop.yaml): rebuilds the prompt each round
    methods.py         the context methods and their CTX_* settings: evict reasoning, window, early stop, reasoning cap
    self_manage.py     self-management: a manager (manager.py) rewrites the history each round
    spatial_oracle.py  LIBERO environments whose observations add what the robot touched and where objects are
"""
