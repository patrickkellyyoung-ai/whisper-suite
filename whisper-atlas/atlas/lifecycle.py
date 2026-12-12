class RuntimeState:
    def __init__(self):
        self.state = 'CREATED'

    def initialize(self):
        if self.state != 'CREATED':
            raise RuntimeError('Invalid state transition')
        self.state = 'INITIALIZING'

    def ready(self):
        if self.state != 'INITIALIZING':
            raise RuntimeError('Invalid state transition')
        self.state = 'READY'

    def stopping(self):
        if self.state not in ['READY', 'STOPPING']:
            raise RuntimeError('Invalid state transition')
        self.state = 'STOPPING'

    def stopped(self):
        if self.state != 'STOPPING':
            raise RuntimeError('Invalid state transition')
        self.state = 'STOPPED'

    def failed(self):
        if self.state != 'STOPPING':
            raise RuntimeError('Invalid state transition')
        self.state = 'FAILED'
