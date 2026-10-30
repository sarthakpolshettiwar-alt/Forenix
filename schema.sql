CREATE TABLE IF NOT EXISTS USB_Device (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_hive TEXT NOT NULL,
    vendor TEXT,
    product TEXT,
    revision TEXT,
    serial_number TEXT NOT NULL,
    friendly_name TEXT,
    parent_id_prefix TEXT,
    last_write_time DATETIME,
    UNIQUE(serial_number, source_hive)
);

CREATE TABLE IF NOT EXISTS User (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    is_verified BOOLEAN DEFAULT 0,
    profile_picture TEXT,
    notify_analysis_complete BOOLEAN DEFAULT 1
);

CREATE TABLE IF NOT EXISTS Login_Attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    success BOOLEAN NOT NULL,
    method TEXT NOT NULL, -- 'password' or 'google'
    ip_address TEXT
);

CREATE TABLE IF NOT EXISTS PasswordReset (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL,
    otp_code TEXT NOT NULL,
    expires_at DATETIME NOT NULL,
    used BOOLEAN DEFAULT 0,
    attempts INTEGER DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS TrustedDevices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    device_token TEXT NOT NULL,
    device_name TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    expires_at DATETIME NOT NULL,
    FOREIGN KEY(user_id) REFERENCES User(id)
);

CREATE TABLE IF NOT EXISTS email_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    upload_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    risk_score INTEGER NOT NULL,
    risk_band TEXT NOT NULL,
    hard_flagged BOOLEAN NOT NULL DEFAULT 0,
    full_result_json TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES User(id)
);

CREATE INDEX IF NOT EXISTS idx_login_attempts_email_ts ON Login_Attempts(email, timestamp);
CREATE INDEX IF NOT EXISTS idx_password_reset_email ON PasswordReset(email, used, expires_at);
CREATE INDEX IF NOT EXISTS idx_trusted_devices_user ON TrustedDevices(user_id);
CREATE INDEX IF NOT EXISTS idx_email_analyses_user ON email_analyses(user_id);

CREATE TABLE IF NOT EXISTS deepfake_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    verdict TEXT NOT NULL,
    calibrated_probability REAL,
    raw_score REAL,
    thresholds_json TEXT NOT NULL,
    reject_reason TEXT,
    per_face_json TEXT,
    quality_json TEXT,
    thumbnail_png BLOB,
    heatmap_png BLOB,
    model_version TEXT NOT NULL,
    protocol_hash TEXT NOT NULL,
    scope_text TEXT NOT NULL,
    channel_results_json TEXT,
    provenance_json TEXT,
    overall_verdict TEXT,
    FOREIGN KEY(user_id) REFERENCES User(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_deepfake_analyses_user ON deepfake_analyses(user_id);
