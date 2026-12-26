function made = loadSession(path)
%LOADSESSION A session with the model of a .n4a file. Open only a file that you trust.
made = nirs4all.session(); made.model = nirs4all.loadModel(path);
end
