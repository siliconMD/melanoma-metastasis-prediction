# Extracted from JID_Letter_V2_Source_Cohort_Review.py; original SHA256 5e8b77b20ac4482d459714ca4b2e54c934cbc5d7c6cd29c3f73f2c4aaf6baf0e
import pandas as pd

def candidate_masks(d):
    """No outcome argument is used to decide membership. Missing T is retained."""
    all_records = pd.Series(True, index=d.index)
    not_t0_tis = ~d.t_full.isin(['T0', 'TIS'])
    not_insitu = not_t0_tis & ~d.summary_in_situ_flag
    primary_evidence = not_insitu & ~d.breslow_no_tumor
    not_nos = ~d.primary_site.str.startswith('C44.9', na=False)
    return {'Current eligible cohort (unchanged)': all_records, 'Exclude T0/Tis only': not_t0_tis, 'Exclude T0/Tis and summary in situ': not_insitu, 'Exclude T0/Tis, summary in situ and no-tumor code': primary_evidence, 'Same exclusions; C44.0-C44.8 only': primary_evidence & not_nos, 'Same exclusions; C44.9 separate stratum': primary_evidence & ~not_nos}
