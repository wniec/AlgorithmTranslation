"""Reinforcement-learning trainer for the state translator.

``env.TranslationEnv`` turns a BBOB run with one optimizer switch into a contextual
bandit; ``grpo`` trains ``policy.TranslationPolicy`` on it to maximize true downstream
optimization improvement.
"""
