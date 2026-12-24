// Ilma AI — Chat আর Code স্ক্রিন (হোমের কার্ড থেকে খোলে)

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'app_state.dart';
import 'message_view.dart';
import 'preview_screen.dart';
import 'project.dart';
import 'store.dart';
import 'theme.dart';
import 'widgets.dart';

class ChatScreen extends StatefulWidget {
  const ChatScreen({
    super.key,
    required this.app,
    required this.mode,
    this.chatId,
    this.prompt,
  });

  final AppState app;
  final String mode; // chat অথবা code
  final String? chatId;
  final String? prompt;

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _input = TextEditingController();
  final _scroll = ScrollController();
  late final IlmaApi _api = IlmaApi(
    widget.app.store.server,
  ); // নিজের connection, যাতে থামানো যায়
  Chat? _current;
  bool _busy = false;

  AppState get app => widget.app;
  bool get isCode => widget.mode == 'code';

  @override
  void initState() {
    super.initState();
    if (widget.chatId != null) {
      _current = app.chats.where((c) => c.id == widget.chatId).firstOrNull;
    }
    _input.addListener(() => setState(() {}));
    app.addListener(_onApp);
    if (widget.prompt != null) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _send(widget.prompt));
    }
    _scrollDown();
  }

  void _onApp() {
    if (mounted) setState(() {});
  }

  @override
  void dispose() {
    app.removeListener(_onApp);
    _api.stop();
    _input.dispose();
    _scroll.dispose();
    super.dispose();
  }

  void _scrollDown() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) _scroll.jumpTo(_scroll.position.maxScrollExtent);
    });
  }

  Future<void> _send([String? preset]) async {
    final text = (preset ?? _input.text).trim();
    if (text.isEmpty || _busy) return;
    _input.clear();

    var chat = _current;
    if (chat == null) {
      chat = Chat(
        id: DateTime.now().microsecondsSinceEpoch.toString(),
        title: text.length > 50 ? text.substring(0, 50) : text,
        mode: widget.mode,
      );
      app.chats.insert(0, chat);
    }
    chat.messages.add(ChatMessage(role: 'user', content: text));
    final history = List<ChatMessage>.of(chat.messages);
    final reply = ChatMessage(role: 'assistant', content: '');
    chat.messages.add(reply);
    chat.touch();

    setState(() {
      _current = chat;
      _busy = true;
    });
    _scrollDown();

    try {
      final stream = _api.chat(
        history,
        model: app.selectedModel,
        mode: chat.mode,
        web: app.useWeb && app.webEnabled,
        think: app.useThink,
      );
      await for (final ev in stream) {
        if (!mounted) return;
        setState(() {
          switch (ev) {
            case ModelEvent(:final name):
              reply.model = name;
            case StatusEvent(:final kind, :final text):
              final icon =
                  {'plan': '🧭', 'search': '🔎', 'read': '📄'}[kind] ?? 'ℹ️';
              reply.status = '$icon $text';
            case SourcesEvent(:final sources):
              reply.sources = sources;
            case ThinkingEvent(:final text):
              reply.thinking = (reply.thinking ?? '') + text;
            case DeltaEvent(:final text):
              reply.content += text;
          }
        });
        _scrollDown();
      }
    } on IlmaException catch (e) {
      if (reply.content.isEmpty) {
        reply.content = '⚠️ ${e.message}';
        reply.error = true;
      } else {
        reply.content += '\n\n⚠️ ${e.message}';
      }
    } finally {
      reply.status = null;
      if (reply.content.isEmpty) {
        reply.content = '(Stopped)';
        reply.error = true;
      }
      chat.touch();
      await app.saveChats();
      if (mounted) setState(() => _busy = false);
    }
  }

  void _newChat() => setState(() => _current = null);

  void _showChats() {
    final c = context.cz;
    final list = app.chats.where((x) => x.mode == widget.mode).toList();
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (ctx) => SafeArea(
        child: ConstrainedBox(
          constraints: BoxConstraints(
            maxHeight: MediaQuery.sizeOf(ctx).height * 0.7,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 0, 20, 8),
                child: Text(
                  isCode ? 'Your projects' : 'Your chats',
                  style: TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    color: c.text,
                  ),
                ),
              ),
              if (list.isEmpty)
                Padding(
                  padding: const EdgeInsets.all(20),
                  child: Text(
                    'Nothing here yet.',
                    style: TextStyle(color: c.muted),
                  ),
                ),
              Flexible(
                child: ListView(
                  shrinkWrap: true,
                  children: [
                    for (final x in list)
                      ListTile(
                        selected: x == _current,
                        leading: Icon(
                          isCode
                              ? Icons.code_rounded
                              : Icons.chat_bubble_outline_rounded,
                          color: c.muted,
                        ),
                        title: Text(
                          x.title,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(color: c.text),
                        ),
                        subtitle: Text(
                          timeAgo(x.updatedAt),
                          style: TextStyle(color: c.muted, fontSize: 12),
                        ),
                        onTap: () {
                          Navigator.pop(ctx);
                          setState(() => _current = x);
                          _scrollDown();
                        },
                      ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final messages = _current?.messages ?? [];
    final (Color chipColor, IconData chipIcon) = isCode
        ? (const Color(0xFF60A5FA), Icons.code_rounded)
        : (const Color(0xFFC084FC), Icons.chat_bubble_rounded);

    return CzBackground(
      child: Scaffold(
        appBar: AppBar(
          titleSpacing: 0,
          title: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(chipIcon, size: 14, color: chipColor),
                  const SizedBox(width: 5),
                  Flexible(
                    child: Text(
                      isCode ? 'Ilma Code' : 'Ilma Chat',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: chipColor,
                      ),
                    ),
                  ),
                ],
              ),
              Text(
                _current?.title ?? (isCode ? 'New project' : 'New chat'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.w600,
                  color: c.text,
                ),
              ),
            ],
          ),
          actions: [
            _ModelPicker(app: app, enabled: !_busy),
            IconButton(
              tooltip: isCode ? 'Your projects' : 'Your chats',
              icon: const Icon(Icons.history_rounded),
              onPressed: _busy ? null : _showChats,
            ),
            IconButton(
              tooltip: 'New',
              icon: const Icon(Icons.add_comment_outlined),
              onPressed: _busy ? null : _newChat,
            ),
          ],
        ),
        body: SafeArea(
          top: false,
          child: Column(
            children: [
              Expanded(
                child: messages.isEmpty
                    ? _Empty(code: isCode, onPick: _send)
                    : ListView.builder(
                        controller: _scroll,
                        padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
                        itemCount: messages.length,
                        itemBuilder: (_, i) {
                          final streaming = _busy && i == messages.length - 1;
                          final m = messages[i];
                          final view = MessageView(
                            message: m,
                            streaming: streaming,
                          );
                          final showProject =
                              isCode &&
                              m.role == 'assistant' &&
                              !m.error &&
                              !streaming &&
                              parseFiles(m.content).isNotEmpty;
                          if (!showProject) return view;
                          return Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              view,
                              ProjectCard(
                                files: mergeFiles(messages.take(i + 1)),
                                title: _current!.title,
                              ),
                              const SizedBox(height: 16),
                            ],
                          );
                        },
                      ),
              ),
              _composer(c),
            ],
          ),
        ),
      ),
    );
  }

  Widget _tool(CzColors c, String label, bool on, ValueChanged<bool> onTap) {
    return Padding(
      padding: const EdgeInsets.only(right: 8),
      child: Semantics(
        button: true,
        toggled: on,
        child: GestureDetector(
          onTap: () => onTap(!on),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(
              color: on ? c.accent.withAlpha(40) : c.panel2,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: on ? c.accent : c.border),
            ),
            child: Text(
              label,
              style: TextStyle(
                fontSize: 13,
                color: on ? c.accentText : c.muted,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _composer(CzColors c) {
    final canSend = _input.text.trim().isNotEmpty;
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 4, 12, 12),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(bottom: 8, left: 4),
            child: Row(
              children: [
                if (app.webEnabled) _tool(c, '🌐 Web', app.useWeb, app.setWeb),
                _tool(c, '🧠 Think', app.useThink, app.setThink),
              ],
            ),
          ),
          _composerBox(c, canSend),
        ],
      ),
    );
  }

  Widget _composerBox(CzColors c, bool canSend) {
    return SizedBox(
      width: double.infinity,
      child: Container(
        decoration: BoxDecoration(
          color: c.panel2,
          borderRadius: BorderRadius.circular(26),
          border: Border.all(color: c.accent.withAlpha(120)),
          boxShadow: [
            BoxShadow(
              color: c.accent.withAlpha(c.isLight ? 30 : 60),
              blurRadius: 20,
              spreadRadius: -8,
            ),
          ],
        ),
        padding: const EdgeInsets.only(left: 18, right: 6),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Expanded(
              child: TextField(
                controller: _input,
                minLines: 1,
                maxLines: 6,
                textInputAction: TextInputAction.newline,
                style: TextStyle(color: c.text),
                decoration: InputDecoration(
                  hintText: isCode
                      ? 'Describe the project you want…'
                      : 'Message Ilma AI…',
                  hintStyle: TextStyle(color: c.muted),
                  border: InputBorder.none,
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.only(bottom: 5),
              child: GestureDetector(
                onTap: _busy ? _api.stop : (canSend ? _send : null),
                child: Semantics(
                  button: true,
                  label: _busy ? 'Stop' : 'Send',
                  child: AnimatedOpacity(
                    duration: const Duration(milliseconds: 150),
                    opacity: _busy || canSend ? 1 : 0.4,
                    child: Container(
                      width: 44,
                      height: 44,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        gradient: _busy ? null : c.accentGrad,
                        color: _busy ? CzColors.err : null,
                      ),
                      child: Icon(
                        _busy ? Icons.stop_rounded : Icons.arrow_upward_rounded,
                        color: Colors.white,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ModelPicker extends StatelessWidget {
  const _ModelPicker({required this.app, required this.enabled});

  final AppState app;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return PopupMenuButton<String>(
      tooltip: 'Choose a model',
      enabled: enabled && app.models.isNotEmpty,
      initialValue: app.selectedModel,
      onSelected: app.selectModel,
      itemBuilder: (_) => [
        for (final m in app.models)
          PopupMenuItem<String>(
            value: m.id,
            enabled: m.status != 'off',
            child: SizedBox(
              width: 250,
              child: Row(
                children: [
                  GlossyIcon(
                    modelInfo[m.id]?.icon ?? Icons.auto_awesome,
                    from: modelInfo[m.id]?.g1 ?? Colors.white,
                    to: modelInfo[m.id]?.g2 ?? c.accent,
                    size: 26,
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          m.name,
                          style: TextStyle(
                            fontWeight: FontWeight.w700,
                            color: c.text,
                          ),
                        ),
                        Text(
                          modelInfo[m.id]?.title ?? m.tagline,
                          style: TextStyle(fontSize: 12, color: c.muted),
                        ),
                      ],
                    ),
                  ),
                  if (m.id == app.selectedModel)
                    Icon(Icons.check_rounded, color: c.accentText)
                  else if (m.status != 'ready')
                    CzBadge.forModel(m, app.plansEnabled),
                ],
              ),
            ),
          ),
      ],
      child: Container(
        margin: const EdgeInsets.symmetric(horizontal: 2),
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        decoration: BoxDecoration(
          color: c.panel2,
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: c.border),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(
              Icons.auto_awesome_rounded,
              size: 15,
              color: Color(0xFFFACC15),
            ),
            const SizedBox(width: 5),
            Text(
              app.currentModel?.shortName ?? 'Ilma AI',
              style: TextStyle(
                fontWeight: FontWeight.w700,
                color: c.text,
                fontSize: 13.5,
              ),
            ),
            Icon(Icons.arrow_drop_down_rounded, color: c.muted),
          ],
        ),
      ),
    );
  }
}

class _Empty extends StatelessWidget {
  const _Empty({required this.code, required this.onPick});

  final bool code;
  final void Function(String) onPick;

  static const _chat = [
    ('Explain loops in Python', 'Python-এ loop কী? সহজ করে উদাহরণ দিয়ে বোঝাও'),
    ('Build a Snake game', 'HTML দিয়ে একটা Snake game বানাও'),
    (
      'Fix a Python error',
      "TypeError: 'NoneType' object is not subscriptable — মানে কী?",
    ),
  ];
  static const _code = [
    (
      'Todo app (HTML, CSS, JS)',
      'HTML, CSS, JavaScript দিয়ে একটা Todo app বানাও, localStorage-এ সেভ হবে',
    ),
    ('Flask blog with login', 'Flask দিয়ে login system সহ একটা blog বানাও'),
    (
      'Express REST API',
      'Node.js আর Express দিয়ে একটা REST API বানাও, products-এর CRUD সহ',
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 20),
      children: [
        Center(
          child: Image.asset(
            code ? 'assets/code3d.webp' : 'assets/chat3d.webp',
            width: 110,
            height: 110,
          ),
        ),
        const SizedBox(height: 10),
        Text(
          code ? 'What are we building?' : 'What would you like to learn?',
          textAlign: TextAlign.center,
          style: TextStyle(
            fontSize: 24,
            fontWeight: FontWeight.w800,
            color: c.text,
          ),
        ),
        const SizedBox(height: 6),
        Text(
          code
              ? 'Describe your project. Ilma AI plans it, writes every file with a README, and lets you run it.'
              : 'Chat about anything, learn to code step by step, or build a small game and play it here.',
          textAlign: TextAlign.center,
          style: TextStyle(color: c.muted, height: 1.45),
        ),
        const SizedBox(height: 22),
        for (final (label, prompt) in code ? _code : _chat)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: CzCard(
              radius: 16,
              padding: const EdgeInsets.all(14),
              onTap: () => onPick(prompt),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    label,
                    style: TextStyle(
                      fontWeight: FontWeight.w700,
                      color: c.text,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(prompt, style: TextStyle(fontSize: 13, color: c.muted)),
                ],
              ),
            ),
          ),
      ],
    );
  }
}

/// Code মোডে: পুরো প্রজেক্টের ফাইল আর "চালাও" বোতাম
class ProjectCard extends StatelessWidget {
  const ProjectCard({super.key, required this.files, required this.title});

  final Map<String, String> files;
  final String title;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final paths = files.keys.toList()..sort();
    final preview = buildPreview(files);
    const shown = 8;
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: c.panel2,
        border: Border.all(color: c.borderStrong),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const GlossyIcon(
                Icons.folder_rounded,
                from: Color(0xFFFCD34D),
                to: Color(0xFFF59E0B),
                size: 22,
              ),
              const SizedBox(width: 8),
              Text(
                'Project',
                style: TextStyle(fontWeight: FontWeight.w700, color: c.text),
              ),
              const SizedBox(width: 6),
              Text(
                '${files.length} files',
                style: TextStyle(color: c.muted, fontSize: 13),
              ),
            ],
          ),
          const SizedBox(height: 8),
          for (final p in paths.take(shown))
            Text(
              p,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 12,
                color: c.muted,
              ),
            ),
          if (paths.length > shown)
            Text(
              '+ ${paths.length - shown} more',
              style: TextStyle(fontSize: 12, color: c.muted),
            ),
          if (preview != null) ...[
            const SizedBox(height: 12),
            CzButton(
              label: 'Run project',
              icon: Icons.play_arrow_rounded,
              height: 40,
              pill: false,
              onPressed: () => Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) => PreviewScreen(html: preview, title: title),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
