import '../crypto/field_time.dart';
import '../crypto/merkle.dart';

class LogEvent {
  LogEvent({
    required this.seq,
    required this.eventType,
    required this.entryId,
    required this.manifestHash,
    this.prevEventHash,
    required this.nodeId,
    required this.timestamp,
    required this.eventHash,
    required this.signature,
  });

  final int seq;
  final String eventType;
  final String entryId;
  final String manifestHash;
  final String? prevEventHash;
  final String nodeId;
  final FieldTime timestamp;
  final String eventHash;
  final String signature;

  factory LogEvent.fromJson(Map<String, dynamic> json) {
    return LogEvent(
      seq: (json['seq'] as num).toInt(),
      eventType: json['event_type'] as String,
      entryId: json['entry_id'] as String,
      manifestHash: json['manifest_hash'] as String,
      prevEventHash: json['prev_event_hash'] as String?,
      nodeId: json['node_id'] as String,
      timestamp: FieldTime.parse(json['timestamp'] as String),
      eventHash: json['event_hash'] as String,
      signature: json['signature'] as String,
    );
  }

  Map<String, dynamic> toJson() => {
        'seq': seq,
        'event_type': eventType,
        'entry_id': entryId,
        'manifest_hash': manifestHash,
        'prev_event_hash': prevEventHash,
        'node_id': nodeId,
        'timestamp': timestamp.wire,
        'event_hash': eventHash,
        'signature': signature,
      };

  String canonicalPayload() {
    return [
      seq.toString(),
      eventType,
      entryId,
      manifestHash,
      prevEventHash ?? '',
      nodeId,
      timestamp.signingForm,
    ].join('|');
  }

  String computeEventHash() => sha256Utf8(canonicalPayload());
}
