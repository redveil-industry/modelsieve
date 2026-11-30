# Re-record: from the repo root, with modelsieve installed (pipx install .), run:  vhs demo/demo.tape
Output demo/modelsieve-demo.gif

Set Shell "bash"
Set FontSize 14
Set Width 1420
Set Height 500
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms

Hide
Type "export PS1='$ ' && rm -rf /tmp/modelsieve-demo && mkdir -p /tmp/modelsieve-demo"
Enter
Type "python3 -I demo/make_demo_model.py /tmp/modelsieve-demo/suspicious-model.gguf && cd /tmp/modelsieve-demo && clear"
Enter
Sleep 1s
Show

Type "# a GGUF downloaded from somewhere: is it safe to load?"
Sleep 600ms
Enter
Type "modelsieve suspicious-model.gguf"
Sleep 500ms
Enter
Sleep 7s
