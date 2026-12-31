function made = load_session(path)
%LOAD_SESSION A session with the model of a .n4a file. Open only a file that you trust.
made = nirs4all.session(); made.model = nirs4all.load_model(path);
end
