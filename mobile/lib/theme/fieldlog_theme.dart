import 'package:material_ui/material_ui.dart';

class FieldLogColors {
  static const bg = Color(0xFF070908);
  static const panel = Color(0xFF101614);
  static const glass = Color(0x85101614);
  static const line = Color(0x24FFFFFF);
  static const text = Color(0xFFE6F2EC);
  static const muted = Color(0xFF9BB0A6);
  static const crimson = Color(0xFFEF4444);
  static const emerald = Color(0xFF10B981);
  static const violet = Color(0xFFA78BFA);
  static const amber = Color(0xFFF59E0B);
}

ThemeData buildFieldLogTheme() {
  final base = ThemeData(
    brightness: Brightness.dark,
    useMaterial3: true,
    scaffoldBackgroundColor: FieldLogColors.bg,
    colorScheme: const ColorScheme.dark(
      surface: FieldLogColors.bg,
      primary: FieldLogColors.emerald,
      secondary: FieldLogColors.violet,
      error: FieldLogColors.crimson,
    ),
  );
  return base.copyWith(
    appBarTheme: const AppBarTheme(
      backgroundColor: FieldLogColors.bg,
      foregroundColor: FieldLogColors.text,
      elevation: 0,
    ),
    snackBarTheme: const SnackBarThemeData(
      backgroundColor: FieldLogColors.panel,
      contentTextStyle: TextStyle(color: FieldLogColors.text),
    ),
  );
}
