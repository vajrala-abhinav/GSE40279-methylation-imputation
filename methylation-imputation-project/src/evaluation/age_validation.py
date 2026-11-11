"""Downstream chronological-age validation.

Age must not be used to impute methylation.
Train/freeze the age predictor on appropriate training/reference data, then compare
age prediction from complete versus imputed methylation profiles.
"""
