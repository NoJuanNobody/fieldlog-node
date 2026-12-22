/// Timestamps compatible with fieldlog-node.
///
/// The node stores JSON timestamps with a `Z` suffix (`chrono` serde) but signs
/// the RFC 3339 form produced by `DateTime::to_rfc3339()`, which uses `+00:00`.
class FieldTime {
  FieldTime(this.wire);

  /// Exact timestamp string as stored in JSON.
  final String wire;

  factory FieldTime.now() => FieldTime.fromDateTime(DateTime.now().toUtc());

  factory FieldTime.fromDateTime(DateTime value) {
    final utc = value.toUtc();
    final iso = utc.toIso8601String();
    return FieldTime(iso.endsWith('Z') ? iso : '${iso}Z');
  }

  factory FieldTime.parse(String raw) => FieldTime(raw);

  DateTime get dateTime => DateTime.parse(wire).toUtc();

  /// Canonical form used by fieldlog-node when hashing manifests and log events.
  String get signingForm {
    var value = wire.trim();
    if (value.endsWith('Z')) {
      value = '${value.substring(0, value.length - 1)}+00:00';
    }
    // chrono omits a zero fractional second.
    value = value.replaceFirst(RegExp(r'\.0+(?=\+00:00$)'), '');
    return value;
  }

  Map<String, dynamic> toJson() => {'wire': wire};

  @override
  String toString() => wire;

  @override
  bool operator ==(Object other) => other is FieldTime && other.wire == wire;

  @override
  int get hashCode => wire.hashCode;
}
