import '../crypto/field_time.dart';

class ChunkRef {
  ChunkRef({
    required this.index,
    required this.sha256,
    required this.bytes,
    required this.durationMs,
    required this.savedAt,
  });

  final int index;
  final String sha256;
  final int bytes;
  final int durationMs;
  final FieldTime savedAt;

  factory ChunkRef.fromJson(Map<String, dynamic> json) {
    return ChunkRef(
      index: (json['index'] as num).toInt(),
      sha256: json['sha256'] as String,
      bytes: (json['bytes'] as num).toInt(),
      durationMs: (json['duration_ms'] as num).toInt(),
      savedAt: FieldTime.parse(json['saved_at'] as String),
    );
  }

  Map<String, dynamic> toJson() => {
        'index': index,
        'sha256': sha256,
        'bytes': bytes,
        'duration_ms': durationMs,
        'saved_at': savedAt.wire,
      };
}
