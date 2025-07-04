"""Data preprocessing for network intrusion dataset."""

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

ATTACK_MAP = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

KEY_NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "hot", "num_failed_logins",
    "num_compromised", "num_root", "num_file_creations", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]


def generate_synthetic_dataset(n_samples=10000, random_state=42):
    """Generate a synthetic network traffic dataset for training."""
    rng = np.random.RandomState(random_state)
    records = []

    attack_profiles = {
        "Normal": {
            "weight": 0.5,
            "duration": (0, 300),
            "src_bytes": (0, 5000),
            "dst_bytes": (0, 10000),
            "serror_rate": (0.0, 0.1),
            "rerror_rate": (0.0, 0.1),
            "same_srv_rate": (0.8, 1.0),
            "dst_host_serror_rate": (0.0, 0.1),
        },
        "DoS": {
            "weight": 0.25,
            "duration": (0, 5),
            "src_bytes": (0, 1000),
            "dst_bytes": (0, 500),
            "serror_rate": (0.7, 1.0),
            "rerror_rate": (0.0, 0.3),
            "same_srv_rate": (0.9, 1.0),
            "dst_host_serror_rate": (0.7, 1.0),
        },
        "Probe": {
            "weight": 0.1,
            "duration": (0, 10),
            "src_bytes": (0, 500),
            "dst_bytes": (0, 1000),
            "serror_rate": (0.0, 0.5),
            "rerror_rate": (0.3, 0.9),
            "same_srv_rate": (0.0, 0.3),
            "dst_host_serror_rate": (0.0, 0.5),
        },
        "R2L": {
            "weight": 0.1,
            "duration": (100, 2000),
            "src_bytes": (500, 50000),
            "dst_bytes": (0, 2000),
            "serror_rate": (0.0, 0.2),
            "rerror_rate": (0.0, 0.3),
            "same_srv_rate": (0.5, 1.0),
            "dst_host_serror_rate": (0.0, 0.2),
        },
        "U2R": {
            "weight": 0.05,
            "duration": (10, 500),
            "src_bytes": (100, 10000),
            "dst_bytes": (0, 5000),
            "serror_rate": (0.0, 0.15),
            "rerror_rate": (0.0, 0.1),
            "same_srv_rate": (0.6, 1.0),
            "dst_host_serror_rate": (0.0, 0.15),
        },
    }

    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "smtp", "ftp", "ssh", "dns", "telnet", "other"]
    flags = ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH"]

    for label, profile in attack_profiles.items():
        n = int(n_samples * profile["weight"])
        for _ in range(n):
            row = {}
            row["duration"] = rng.randint(*profile["duration"])
            row["protocol_type"] = rng.choice(protocols)
            row["service"] = rng.choice(services)
            row["flag"] = rng.choice(flags)
            row["src_bytes"] = rng.randint(*profile["src_bytes"])
            row["dst_bytes"] = rng.randint(*profile["dst_bytes"])
            row["label"] = label
            records.append(row)

    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)
