"""
Models package for DCGAN architecture
Contains Generator and Discriminator networks
"""

from .generator import Generator
from .discriminator import Discriminator

__all__ = ['Generator', 'Discriminator']
