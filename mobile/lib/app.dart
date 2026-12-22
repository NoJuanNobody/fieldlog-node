import 'package:material_ui/material_ui.dart';

import 'state/app_controller.dart';
import 'theme/fieldlog_theme.dart';
import 'ui/home_screen.dart';

class FieldLogApp extends StatelessWidget {
  const FieldLogApp({super.key, required this.controller});

  final AppController controller;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'FieldLog',
      debugShowCheckedModeBanner: false,
      theme: buildFieldLogTheme(),
      home: controller.ready
          ? HomeScreen(controller: controller)
          : const Scaffold(
              body: Center(child: CircularProgressIndicator()),
            ),
    );
  }
}
