class EntrySyncRecord {
  EntrySyncRecord({
    required this.localEntryId,
    this.remoteEntryId,
    this.uploadedChunks = 0,
    this.posterUploaded = false,
    this.finalizedRemotely = false,
    this.lastError,
    this.attempts = 0,
    this.origin = 'local',
  });

  final String localEntryId;
  String? remoteEntryId;
  int uploadedChunks;
  bool posterUploaded;
  bool finalizedRemotely;
  String? lastError;
  int attempts;
  String origin;

  bool get pushed =>
      remoteEntryId != null && finalizedRemotely && lastError == null;

  factory EntrySyncRecord.fromJson(Map<String, dynamic> json) {
    return EntrySyncRecord(
      localEntryId: json['local_entry_id'] as String,
      remoteEntryId: json['remote_entry_id'] as String?,
      uploadedChunks: (json['uploaded_chunks'] as num?)?.toInt() ?? 0,
      posterUploaded: json['poster_uploaded'] as bool? ?? false,
      finalizedRemotely: json['finalized_remotely'] as bool? ?? false,
      lastError: json['last_error'] as String?,
      attempts: (json['attempts'] as num?)?.toInt() ?? 0,
      origin: json['origin'] as String? ?? 'local',
    );
  }

  Map<String, dynamic> toJson() => {
        'local_entry_id': localEntryId,
        'remote_entry_id': remoteEntryId,
        'uploaded_chunks': uploadedChunks,
        'poster_uploaded': posterUploaded,
        'finalized_remotely': finalizedRemotely,
        'last_error': lastError,
        'attempts': attempts,
        'origin': origin,
      };
}

class SyncSnapshot {
  SyncSnapshot({
    Map<String, EntrySyncRecord>? records,
    this.lastPullSeq = 0,
    this.lastSyncAt,
    this.lastError,
  }) : records = records ?? <String, EntrySyncRecord>{};

  final Map<String, EntrySyncRecord> records;
  int lastPullSeq;
  String? lastSyncAt;
  String? lastError;

  factory SyncSnapshot.fromJson(Map<String, dynamic> json) {
    final raw = Map<String, dynamic>.from(json['records'] as Map? ?? {});
    return SyncSnapshot(
      records: raw.map(
        (key, value) => MapEntry(
          key,
          EntrySyncRecord.fromJson(Map<String, dynamic>.from(value as Map)),
        ),
      ),
      lastPullSeq: (json['last_pull_seq'] as num?)?.toInt() ?? 0,
      lastSyncAt: json['last_sync_at'] as String?,
      lastError: json['last_error'] as String?,
    );
  }

  Map<String, dynamic> toJson() => {
        'records': records.map((key, value) => MapEntry(key, value.toJson())),
        'last_pull_seq': lastPullSeq,
        'last_sync_at': lastSyncAt,
        'last_error': lastError,
      };
}
