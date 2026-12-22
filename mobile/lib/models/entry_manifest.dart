import '../crypto/field_time.dart';
import '../crypto/merkle.dart' as merkle;
import 'chunk_ref.dart';

class EntryManifest {
  EntryManifest({
    required this.entryId,
    required this.nodeId,
    this.ownerEmail,
    required this.createdAt,
    required this.updatedAt,
    required this.finalized,
    required this.mimeType,
    this.prevHash,
    required this.chunks,
    required this.totalBytes,
    required this.totalDurationMs,
    required this.merkleRoot,
    this.posterSha256,
    this.transcript,
    this.transcriptStatus,
    this.audioMode,
    List<String>? audioSources,
    required this.manifestHash,
    required this.signature,
  }) : audioSources = audioSources ?? <String>[];

  final String entryId;
  final String nodeId;
  String? ownerEmail;
  final FieldTime createdAt;
  FieldTime updatedAt;
  bool finalized;
  final String mimeType;
  final String? prevHash;
  final List<ChunkRef> chunks;
  int totalBytes;
  int totalDurationMs;
  String merkleRoot;
  String? posterSha256;
  String? transcript;
  String? transcriptStatus;
  String? audioMode;
  List<String> audioSources;
  String manifestHash;
  String signature;

  factory EntryManifest.fromJson(Map<String, dynamic> json) {
    return EntryManifest(
      entryId: json['entry_id'] as String,
      nodeId: json['node_id'] as String,
      ownerEmail: json['owner_email'] as String?,
      createdAt: FieldTime.parse(json['created_at'] as String),
      updatedAt: FieldTime.parse(json['updated_at'] as String),
      finalized: json['finalized'] as bool? ?? false,
      mimeType: json['mime_type'] as String? ?? 'video/mp4',
      prevHash: json['prev_hash'] as String?,
      chunks: ((json['chunks'] as List?) ?? const [])
          .map((item) => ChunkRef.fromJson(Map<String, dynamic>.from(item as Map)))
          .toList(),
      totalBytes: (json['total_bytes'] as num?)?.toInt() ?? 0,
      totalDurationMs: (json['total_duration_ms'] as num?)?.toInt() ?? 0,
      merkleRoot: json['merkle_root'] as String? ?? '',
      posterSha256: json['poster_sha256'] as String?,
      transcript: json['transcript'] as String?,
      transcriptStatus: json['transcript_status'] as String?,
      audioMode: json['audio_mode'] as String?,
      audioSources: ((json['audio_sources'] as List?) ?? const [])
          .map((item) => item.toString())
          .toList(),
      manifestHash: json['manifest_hash'] as String? ?? '',
      signature: json['signature'] as String? ?? '',
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'entry_id': entryId,
      'node_id': nodeId,
      if (ownerEmail != null) 'owner_email': ownerEmail,
      'created_at': createdAt.wire,
      'updated_at': updatedAt.wire,
      'finalized': finalized,
      'mime_type': mimeType,
      'prev_hash': prevHash,
      'chunks': chunks.map((chunk) => chunk.toJson()).toList(),
      'total_bytes': totalBytes,
      'total_duration_ms': totalDurationMs,
      'merkle_root': merkleRoot,
      'poster_sha256': posterSha256,
      'transcript': transcript,
      'transcript_status': transcriptStatus,
      if (audioMode != null) 'audio_mode': audioMode,
      'audio_sources': audioSources,
      'manifest_hash': manifestHash,
      'signature': signature,
    };
  }

  String canonicalPayload() {
    return [
      entryId,
      nodeId,
      createdAt.signingForm,
      finalized.toString(),
      mimeType,
      prevHash ?? '',
      merkleRoot,
      totalBytes.toString(),
    ].join('|');
  }

  String computeManifestHash() => merkle.sha256Utf8(canonicalPayload());

  String computeMerkleRoot() =>
      merkle.computeMerkleRoot(chunks.map((chunk) => chunk.sha256).toList());

  EntryManifest copy() => EntryManifest.fromJson(toJson());
}
